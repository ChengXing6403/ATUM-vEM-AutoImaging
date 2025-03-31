#############################################################
# gRPC python helper functions
# -----------------------------------------------------------
# Joachim de Fourestier, Jafar J. Jaeger
#############################################################

# built-in modules
import sys
import os
import uuid
import logging
from datetime import datetime
from pathlib import Path
import threading

# 3rd party modules
import numpy as np
from PIL import Image
import cv2
import colorama

colorama.init()

# this is needed so that the following grpc dependencies resolve correctly
sys.path.append("protos_py")

import grpc
import protos_py.RhodiumAcquisition_pb2 as RhodiumAcquisition
import protos_py.RhodiumDataModel_pb2 as RhodiumDataModel
import protos_py.RhodiumDataModelCommon_pb2 as RhodiumCommon
import protos_py.RhodiumNotification_pb2_grpc as RhNotifications_grpc
import protos_py.RhodiumNotification_pb2 as RhNotifications  # noqa: 401
import protos_py.RhodiumDataModel_pb2_grpc as RhodiumDataModel_grpc  # noqa: 401

G_Logger = None
G_LogPath = None

G_DMS_CONNECTION_STRING = "localhost:50051"
G_GRPC_TIMEOUT_SECONDS = 300.0

# Theoretical max of 16MB for DMS + 1 MB for header / extra metadata
# probably only 13 to 16 bytes, but an extra 1 MB shouldn't hurt
# We need to increase the gRPC message limit if we want to support 16bit images
G_GRPC_MAX_MESSAGE_LENGTH = 1024**2*17

G_DEFAULT_DISPLAY_IMAGES_TIMEOUT_MS = 1000


def GenerateNewClientId():
    '''
    Generates a new clientIdentifier to be used with Rhodium gRPC services.

    Returns:
        ClientIdentifier: the client id object.
    '''
    clientId = RhodiumCommon.ClientIdentity(uid=str(uuid.uuid4()), version='1.0')
    return clientId


def Open_gRPC_connection_to_DMS(connectionString=None, supportLargeImages=True):
    '''
    Opens a gRPC connection to the DMS.

    Args:
        connectionString (str): the connection string, e.g. 127.0.0.1:50051
        supportLargeImages (bool): Whether large or 16 bit image support is required.
            Reserves a larger gRPC max message length.
    
    Returns:
        The gRPC channel.
    '''
    global G_DMS_CONNECTION_STRING
    global G_GRPC_MAX_MESSAGE_LENGTH
    
    opts = None

    if connectionString is None:
        connectionString = G_DMS_CONNECTION_STRING
    if supportLargeImages:
        opts = [('grpc.max_receive_message_length', G_GRPC_MAX_MESSAGE_LENGTH),]

    return grpc.insecure_channel(connectionString, options=opts)


def GetBitmapById(bitmapId, dms_stub, clientId):
    '''
    Gets the Bitmap element from DMS given the bitmap ID.
 
    Args:
        bitmapId (str): The bitmap's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
 
    Returns:
        Element: the DMS bitmap element / object.
    '''
    request = RhodiumAcquisition.BasicIdentifier(client_id=clientId, id=bitmapId)
    return dms_stub.GetBitmap(request)


def findAcquisitionImage(elementId, dms_stub, clientId):
    '''
    Gets the acquisition image element from DMS given the element/acquisition ID, or the first placeable element if a group id is given.
 
    Args:
        elementId (str): The acquistiton's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
 
    Returns:
        Element: the DMS element object.
    '''
    identifier = RhodiumAcquisition.BasicIdentifier(client_id=clientId, id=elementId)

    # We use the placeable stream for groups, and getElement for a single item
    # This helper function will try both and essentially guess
    # the correct method for the function caller...

    # first, we try it as if we got an element id
    element = dms_stub.GetElement(identifier)
    if (element.type == RhodiumDataModel.ElementType.ELEMENT_LEAF_PLACEABLE
    or element.type == RhodiumDataModel.ElementType.ELEMENT_ACQUISITION_ITEM):
        return element

    # otherwise, we try it as if we got a group id
    # Would could check for type == ELEMENT_GROUP_PLACEABLE, but let's try just it the call anyway...
    stream = dms_stub.GetPlaceableStream(identifier)
    for element in stream:
        if element.type == RhodiumDataModel.ElementType.ELEMENT_LEAF_PLACEABLE:
            return element

    return None


def GetAquisitionAsImageBuffer(acquisitionId, dms_stub, clientId):
    '''
    Gets an acquisition image from the DMS given the acquisition ID in an image buffer
 
    Args:
        acquisitionId (str): The acquisition's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
    
    Returns:
        (image buffer): numpy array that can be used as an image (PIL/Pillow) buffer. None if failed.
    '''
    acquisitionImg = findAcquisitionImage(acquisitionId, dms_stub, clientId)
    if (acquisitionImg is None):
        printLog(f'ERROR: Image id for Acquisition (Id={acquisitionId}) not found.')
        return None
    
    # gets the bitmap for the base pyramid level, for the first channel
    # check if the placeable represent id is available, otherwise just use the acquisitionId
    if len(acquisitionImg.placeable.represents_id) == 0:
        request = RhodiumAcquisition.BasicIdentifier(client_id=clientId, id=acquisitionId)
    else:
        request = RhodiumAcquisition.BasicIdentifier(client_id=clientId, id=acquisitionImg.placeable.represents_id)

    # For now, we just get the first channel of the image.
    # In some cases, there are two channels, or uncommonly even more...
    channel = None
    for channelDetails in dms_stub.GetChannelStream(request):
        channel = channelDetails
        break

    # The image channel will have and image pyramid
    # For now, we only need to get the pyramid base image (the highest resolution one).
    bitmap = None
    if channel is not None:
        for aBitmap in channel.bitmaps:
            if aBitmap.pyramid_level == 0:
                bitmap = aBitmap
                break
    
    # if no images were found or no image pyramid base level image was found,
    # there's nothing to display so exit the function early
    if bitmap is None:
        printLog('ERROR: Could not find bitmap...')
        return None

    return GetBitmapItemAsImageBuffer(bitmap=bitmap, dms_stub=dms_stub, clientId=clientId)


def dtype_for_pixelType(pixelType):
    '''
    Gets the appropriate numpy datatype for the given pixel type / bit depth.

    Args:
        pixelType: the Rhodium DataModel Common PixelType.
    
    Returns:
        The numpy dtype to use.
    '''
    pxType = RhodiumCommon.PixelType

    if pixelType == pxType.RGB16 or pixelType == pxType.RGB16:
        return np.uint16
    elif pixelType >= pxType.RGB24:
        return np.uint32
    elif pixelType >= pxType.INT16:
        return np.uint16
    else:
        return np.uint8


def GetBitmapItemAsImageBuffer(bitmap, dms_stub, clientId):
    '''
    Gets the bitmap image in a buffer given a DMS bitmap item / element.

    Args:
        bitmap (bitmapDetails): the bitmap details DMS object.
        dms_stub: dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id.

    '''
    if bitmap is None or not hasattr(bitmap, 'details'):
        printLog('ERROR: invalid DMB bitmap item given...')
        return None
    # Prepare a buffer object to load in the pixel from all the blocks that form the image.
    # Similar to getting "tiles" to form a "mosaic"...
    # We need the pixel type or bit depth (e.g., 8-bit, 16, etc.) to allocate the buffer/data accordingly
    np_dtype = dtype_for_pixelType(bitmap.details.pixel_type)
    imageSize = (bitmap.details.pixel_count_y, bitmap.details.pixel_count_x)
    buffer = np.zeros(imageSize, dtype=np_dtype)

    # get the all blocks for the given bitmap ip and insert the image data into
    # our buffer accordingly (based on their position and dimensions)
    blockRequest = RhodiumAcquisition.BlockDownloadRequest(client_id=clientId, bitmap_id=bitmap.bitmap_id,
        start_x=0, start_y=0,
        pixel_count_x=imageSize[1],
        pixel_count_y=imageSize[0])
    for block in dms_stub.DownloadBlocks(blockRequest):
        nbuffer = np.frombuffer(block.pixel_data, dtype=np_dtype)
        b_start_x = block.start_x
        b_start_y = block.start_y
        bpc_x = block.pixel_count_x
        bpc_y = block.pixel_count_y
        nbuffer = np.reshape(nbuffer, (bpc_y, bpc_x))
        buffer[
            b_start_y:b_start_y+bpc_y,
            b_start_x:b_start_x+bpc_x
        ] = nbuffer
    
    return buffer


def EnsureParentFolders(path, verbose=False):
    '''
    Checks and creates the parent folders recursively as needed for a given file path.

    Args:
        path: The path to where a potential file might be written/created.

    Returns:
        True, if the folders exists or were created successfully. False otherwise.
    '''
    try:
        pDir = Path(path).parent
        sDir = str(pDir.resolve().absolute())
        if pDir.is_dir():
            if verbose:
                printLog(f'Directory already exists: {sDir}')
        else:
            os.makedirs(pDir, exist_ok=True)
            if verbose:
                printLog(f'Directory was created successfully: {sDir}')
    except OSError:
        printLog(f'ERROR!: Directory could not be created: {sDir}')
        return False
    return True


def SaveImageBufferToFile(buffer, filepath):
    '''
    Saves a give image buffer to disk given a file path.

    Args:
        buffer (ndarray): a numpy array of the image.
        filepath (str/Path): a file path to save the image. Existing files will be replaced.
    '''
    if buffer is None:
        printLog('ERROR: the image buffer is empty / None.')
        return
    
    try:
        # PIL Image size uses (width, height)
        # numpy array shape uses (height, width)
        # https://stackoverflow.com/a/49085364/883015
        # imageSize = buffer.shape
        # so we need to flip (height, width) shape to (width, height) size to use it with PIL
        imageSize = (buffer.shape[1], buffer.shape[0])
        image = Image.frombuffer(mode='L', size=imageSize, data=buffer)
        EnsureParentFolders(path=filepath)
        image.save(filepath)
    except Exception:
        printLog('ERROR: could not save image to specified path.')


def SaveAcquisitionToFile(acquisitionId, dms_stub, clientId, path):
    '''
    Save an acquisition image from the DMS given the acquisition ID to disk.
 
    Args:
        acquisitionId (str): The acquisition's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
        path (str): The file path to save image to.
    '''
    buffer = GetAquisitionAsImageBuffer(acquisitionId=acquisitionId, dms_stub=dms_stub, clientId=clientId)
    if buffer is None:
        printLog(f'ERROR: Could not get image buffer for acquisitionId="{acquisitionId}" ...')
        return
    else:
        SaveImageBufferToFile(buffer=buffer, filepath=path)


def displayAcquisition(acquisitionId, dms_stub, clientId, name, saveToFile=False):
    '''
    Displays an acquisition image from the DMS given the acquisition ID
 
    Args:
        acquisitionId (str): The acquisition's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
        name (str): The name or title of the image display window.
        saveToFile (bool): whether to save the image to a file or not. Files with the same name WILL be replaced.
    '''
    buffer = GetAquisitionAsImageBuffer(acquisitionId=acquisitionId, dms_stub=dms_stub, clientId=clientId)
    if buffer is None:
        printLog(f'ERROR: Could not get image buffer for name="{name}" acquisitionId="{acquisitionId}" ...')
        return

    # save the image on disk
    if saveToFile:
        imageSize = buffer.shape
        image = Image.frombuffer(mode='L', size=imageSize, data=buffer)
        image.save(f'{name}.jpg')

    # Display the image
    # image.show()
    # cv2.imshow(winname=name, mat=ImageFromPIL2CV(image))
    cv2.imshow(winname=name, mat=buffer)


def displayAcquisitionAndWait(acquisitionId, dms_stub, clientId, name, saveToFile=False, waitForUserMilliseconds=0):
    '''
    Displays an acquisition image from the DMS given the acquisition ID.
    This is the same as displayAcquisition() but waits for a timeout, key press, or window to be closed.
 
    Args:
        acquisitionId (str): The acquisition's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
        name (str): The name or title of the image display window.
        saveToFile (bool): whether to save the image to a file or not. Files with the same name WILL be replaced.
        waitForUserMilliseconds (int): The time to wait (for a key or closing the windows)
            before dimissing all image display windows. Use 0 to wait indefinitely.
    '''
    
    displayAcquisition(
        acquisitionId=acquisitionId,
        dms_stub=dms_stub,
        clientId=clientId,
        name=name,
        saveToFile=saveToFile)

    # wait for the user to close the window with a timeout
    cv2.waitKey(waitForUserMilliseconds)

    # destroy/close any open image windows
    cv2.destroyAllWindows()


def ImageFromPIL2CV(image):
    '''
    Converts a PIL image object to a usable object for open-cv python.
 
    Args:
        image : the PIL Image object.
 
    Returns:
        an open-cv usable image/matrix/array object
    '''
    opencvImage = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return opencvImage


def CreateNewProject(project_name, dms_stub, clientId):
    '''
    Creates a new project in the DMS and returns the project id of the created project.
 
    Args:
        project_name : the name of the project.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
 
    Returns:
        str: the DMS project id.
    '''
    printLog(f'Creating project with name "{project_name}"...')
    project = RhodiumDataModel.ElementBasics(client_id=clientId, type=RhodiumDataModel.ElementType.ELEMENT_PROJECT, name=project_name)
    result = dms_stub.AddElement(project, timeout=G_GRPC_TIMEOUT_SECONDS)

    if not result.status == RhodiumCommon.ResponseStatus.SUCCESS:
        printLog(f'ERROR: {result.message}')
        sys.exit()
    
    printLog(f'Created project ID={result.element_id} Name={project_name}')
    project_id = result.element_id

    return project_id


def checkIfProjectExists(project_id, dms_stub, clientId):
    '''
    Checks if a given project exists in the DMS based on the project ID.
 
    Args:
        project_id (str): The project's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
 
    Returns:
        bool: True if the project was found. False otherwise.
    '''
    # goes through the list of projects until the one we want (based on the id) is found
    # then return a boolean on wheter or not the project was found.
    request = RhodiumAcquisition.BasicIdentifier(client_id=clientId, id=project_id)
    for element in dms_stub.GetProjectStream(request):
        if (element.type == RhodiumDataModel.ElementType.ELEMENT_PROJECT and
            element.self.element_id == project_id
        ):
            return True
    return False


def GetProjectList(dms_stub, clientId):
    '''
    Gets a list of the existing projects in the DMS.
    Each item in the list has the following properties:
    - id : the project id string
    - name : the name of the project element
    - metadata : json metadata
 
    Args:
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
 
    Returns:
        list: the list of projects found. Empty list otherwise.
    '''

    projects = []

    # goes through the list of projects and them to a list.
    request = RhodiumAcquisition.BasicIdentifier(client_id=clientId)
    for element in dms_stub.GetProjectStream(request):
        if (element.type == RhodiumDataModel.ElementType.ELEMENT_PROJECT):
            projects.append({
                "id": element.self.element_id,
                "name": element.self.name,
                # "metadata": element.self.json_metadata,
            })
    return projects


def GetProjectIdByName(project_name, dms_stub, clientId):
    '''
    Gets the first project with a matching name in the DMS returns the project ID.
 
    Args:
        project_id (str): The project's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
 
    Returns:
        str: the project ID, return None if no project matching was found.
    '''
    # goes through the list of projects until the one that matches the given project name is found
    for project in dms_stub.GetProjectStream(clientId):
        if (project.type == RhodiumDataModel.ElementType.ELEMENT_PROJECT and
            project.self.name == project_name
        ):
            return project.self.element_id
    return None


def setupLogger(logPath, loggerName=__name__, logLevel=logging.NOTSET, logFormat='%(message)s'):
    '''
    Sets up a logger to print and save log entries to file if logging is needed.
    Defines both G_Logger and G_LogPath.

    Args:
        logPath: the file path to write log entries to.
        loggerName: the name or id of the logger.
        logLevel: the logging level, see https://docs.python.org/3/library/logging.html
        logFormat: the log message formating.
    '''
    global G_Logger
    global G_LogPath

    if G_Logger is None:
        G_Logger = logging.getLogger(loggerName)
        G_LogPath = logPath
        logging.basicConfig(
            filename=logPath,
            format=logFormat,
            level=logLevel)
    else:
        y = colorama.Fore.YELLOW
        z = colorama.Fore.RESET
        printLog(f'{y}[WARNING]{z} Logger "{loggerName}" is already setup at path "{G_LogPath}".')


def printLog(msg, doPrint=True, skipTimestamp=False):
    '''
    Prints the given string and logs it if a logger is defined (G_Logger global var).
    You can use setupLogger() to define a logger.
    This is the "main" print function, please use this instead of print() whenever possible.

    Args:
        msg (str): the message to print / log.
        doPrint (bool): whether to print or not.
        skipTimestamp (bool): whether to skip pre-appending a timestamp or not.
    '''
    _msg = msg
    if not skipTimestamp:
        s_timestamp = timestamp()
        _msg = f'[{s_timestamp}] {_msg}'
    if doPrint:
        print(_msg)
    global G_Logger
    if G_Logger is not None:
        # strip colorama color strings when logging to file
        _msg = stripColors(_msg)
        G_Logger.debug(_msg)


def printStep(stepText):
    '''
    Print the given string in a new line with a timestamp, useful for logging.
    Logs the message if a logger is defined (G_Logger global var), see printLog().
 
    Args:
        stepText (str): the text to print to console.
    
    Returns:
        str: the message that was printed.
    '''
    # print the step text in green
    c = colorama.Fore.GREEN
    z = colorama.Fore.RESET
    _msg = f'\n[{timestamp()}] {c}{stepText}{z}'
    printLog(_msg, skipTimestamp=True)
    return _msg


def printResponse(response, skipTimestamp=True, skipNewLines=False):
    '''
    Converts a given GRPC reponse to a string and prints it intended to console.
    Does nothing if the response is None.
 
    Args:
        response : a GRPC response object.
        skipTimestamp (bool): whether to skip pre-appending a timestamp or not.
    '''
    if response is not None:
        fmt = formatResponse(response)
        if skipNewLines:
            fmt = fmt.strip()
        return printLog(fmt, skipTimestamp=skipTimestamp)


def stripColors(msg):
    '''
    Strips colorama color strings for a given string.

    Args:
        msg (str): the string.
    
    Returns:
        str: the string with colorama color strings stripped away.
    '''
    _msg = msg
    _msg = _msg.replace(colorama.Fore.GREEN, '')
    _msg = _msg.replace(colorama.Fore.CYAN, '')
    _msg = _msg.replace(colorama.Fore.RED, '')
    _msg = _msg.replace(colorama.Fore.YELLOW, '')
    _msg = _msg.replace(colorama.Fore.RESET, '')
    return _msg


def formatResponse(response):
    '''
    Converts a given GRPC reponse to a string and indents it for nicer printing to console.
 
    Args:
        response : a GRPC response object.
    
    Returns:
        str: the formated string of the response.
    '''
    # Makes a GRPC response into a more nicely indented string
    responseStr = str(response)
    dlim = '\n\t'
    lines = responseStr.rstrip().split('\n')
    fmt = dlim.join(lines)
    fmt = dlim + fmt.strip()
    return fmt


def handle_gRPC_error(e):
    '''
    A generic handler for GRPC errors. Print the Status code and error message to the console.
 
    Args:
        response : a GRPC response object.
    
    Returns:
        str: the formated string of the response.
    '''
    msg = e.details()
    status_code = e.code()
    # print the error in red
    r = colorama.Fore.RED
    z = colorama.Fore.RESET
    error_msg = f'{status_code.name} => {msg}'
    printLog(f'{r}ERROR!:{z} {error_msg}')
    return f'ERROR!: {error_msg}'


def handle_RhDMS_Notifications(dms_channel, handler_func=None, printMessages=True):
    '''
    Subscribes to Rhodium DMS notifications/messages and handles them on a separate thread.

    Args:
        dms_channel (GRPC channel): the GRPC channel to Rhodium DMS
        handler_func(message) (function): a callback function, to call when a new message is received.
        printMessages (bool): Whether or not to print the notifications.
    '''
    # setup the threading function to be used.
    def ___handle_notifs(channel):
        try:
            stub = RhNotifications_grpc.NotificationManagementStub(channel)
            notifStream = stub.NotificationSubscribe(NewProtobufEmpty())
            # if we use stub.NotificationClientSubscribe instead, it filters out notifications we produce
            # with our clientId. Essentially, ignore notifications we have produced ourselves.

            # loop that handles the notifications
            for notif in notifStream:
                # make None/null checks throughout
                if notif is not None and notif.notifications is not None:
                    for message in notif.notifications:
                        if message is not None:
                            
                            if printMessages:
                                # print the notification with some color
                                c = colorama.Fore.CYAN
                                y = colorama.Fore.YELLOW
                                z = colorama.Fore.RESET
                                fmt_msg = formatResponse(message)
                                printLog(f'[{y}DMS {c}Notification{z}] {fmt_msg}')

                            if callable(handler_func):
                                # call the handler / callback function if one is provided
                                handler_func(message)

        except grpc.RpcError as e:
            msg = e.details()
            # ignore the channel closed error message since this occurs when the main thread
            # is done with the granule...
            if "channel closed" not in msg.lower():
                handle_gRPC_error(e)

    # setup and run the thread
    notifThread = threading.Thread(target=___handle_notifs, args=(dms_channel,), daemon=True)
    notifThread.start()


def NewProtobufEmpty():
    '''
    Gives a new "empty" protobuf value. Used with GRPC calls that need "google.protobuf.Empty".
 
    Returns:
        google.protobuf.Empty object.
    '''
    # the 'empty' protobuf parameter
    return RhodiumCommon.google_dot_protobuf_dot_empty__pb2.Empty()


def timestamp(showSubSeconds=False):
    '''
    Creates a timestamp string as "YYYY/MM/DD HH:MM:SS.ms"

    Args:
        showSubSeconds (bool): whether or not to show the milliseconds/microseconds.
 
    Returns:
        str: the current timestamp
    '''
    timeFormat = "%Y/%m/%d %H:%M:%S"
    if showSubSeconds:
        timeFormat = "%Y/%m/%d %H:%M:%S.%f"
    return datetime.now().strftime(timeFormat)


def timestamp_dms_name_safe():
    '''
    Creates a timestamp string that is safe to use for DMS element names as "DD-MM-YYYY_HH-MM-SS".
 
    Returns:
        str: the current timestamp.
    '''
    return datetime.now().strftime("%d-%m-%Y_%H-%M-%S")


def time_diff(startTime, endTime):
    '''
    Calculates the time different between two timestamps as given by timestamp().
 
    Returns:
        (timedelta): the time delta.
    '''
    fmt = '%Y/%m/%d %H:%M:%S'
    fmt2 = '%Y/%m/%d %H:%M:%S.%f'
    date1 = datetime.strptime(startTime, fmt2 if '.' in startTime else fmt)
    date2 = datetime.strptime(endTime,  fmt2 if '.' in endTime else fmt)

    delta = date2 - date1
    return delta

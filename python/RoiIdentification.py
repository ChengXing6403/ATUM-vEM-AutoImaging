#############################################################
#  Takes the DMS ID of the overview acquisition
#  Downloads the blocks required for the level 0 bitmap of the first channel of the supplied acquisition
#  Return pixel cordinate
# -----------------------------------------------------------
# Yasamin Sartipi
# Started: October 28, 2024
#############################################################

import json
import sys
import cv2
import grpc
import RhDmsUtils as Rh

from fix_imports import *
from PIL import Image

G_CLIENT_ID = Rh.GenerateNewClientId()

def main():
    if len(sys.argv) != 2:
        print("Usage: script.py <input1> <input2>")
        sys.exit(1)

    global G_CLIENT_ID

    try:
        Rh.printStep(f'Connecting to Rhodium DMS at {Rh.G_DMS_CONNECTION_STRING}...')

        # get Acquisition id
        acqId = sys.argv[1]
        #acqId ="671ab29c52a4ea023609275b"

        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:

            # setup DMS stub with given gRPC communication channel
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)
            # 1. save and show the Acquisition
            displayAcquisition(acqId, dms_stub, G_CLIENT_ID,"Overview")
            # 2. todo Select region of intrest and extract pixel cordinate
            # 3. return the pixel cordinate
            jsonValue = json.dumps({
                        "RoICenterCordinate": {
                            "Unit": "um",
                            "X": 250, # x pixel cordinate
                            "Y": 250, # y pixel cordinate
                        }
                    })
            print(jsonValue)

    except grpc.RpcError as e:
        # a GRPC related error occurred, we handle it here and print an error message.
        Rh.handle_gRPC_error(e)
        

def displayAcquisition(acquisitionId, dms_stub, clientId, name, saveToFile=True):
    '''
    Displays an acquisition image from the DMS given the acquisition ID
 
    Args:
        acquisitionId (str): The acquisition's element id.
        dms_stub : the Rhodium DMS GRPC stub.
        clientId (ClientIdentity): the grpc client id object.
        name (str): The name or title of the image display window.
        saveToFile (bool): whether to save the image to a file or not. Files with the same name WILL be replaced.
    '''
    buffer = Rh.GetAquisitionAsImageBuffer(acquisitionId=acquisitionId, dms_stub=dms_stub, clientId=clientId)
    if buffer is None:
        print(f'ERROR: Could not get image buffer for name="{name}" acquisitionId="{acquisitionId}" ...')
        return

    # save the image on disk
    if saveToFile:
        imageSize = buffer.shape
        image = Image.frombuffer(mode='L', size=imageSize, data=buffer)
        image.save(f'{name}.jpg')
        # show the image
        image.show()
       
# This is the part that is executes first when the script is run by itself.
if __name__ == "__main__":
    main()


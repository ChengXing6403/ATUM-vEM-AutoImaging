#############################################################
# gRPC python example to display an image from the latest
# available project and save it to a file.
# -----------------------------------------------------------
# Joachim de Fourestier
# Started: October 10, 2024
#############################################################

# this is needed so that the following grpc dependencies resolve correctly
from fix_imports import *

import grpc
import RhDmsUtils as Rh

G_CLIENT_ID = Rh.GenerateNewClientId()

# Theoretical max of 16MB for DMS + 1 MB for header / extra metadata
# probably only 13 to 16 bytes, but an extra 1 MB shouldn't hurt
# We need to increase the gRPC message limit if we want to support 16bit images
MAX_MESSAGE_LENGTH = 1024**2*17

def main():
    global G_CLIENT_ID

    # We use GRPC to communicate with Rh DMS
    # NOTE!: All GRPC and related calls should be done within a try-except
    # statement that handles the "grpc.RpcError" error type
    try:
        # We start with the DMS connection to setup a project and site in the DMS
        Rh.printStep(f'Connecting to Rhodium DMS at {Rh.G_DMS_CONNECTION_STRING}...')

        with grpc.insecure_channel(Rh.G_DMS_CONNECTION_STRING, options=[
            ('grpc.max_receive_message_length', MAX_MESSAGE_LENGTH),
        ]) as dms_channel:

            # setup DMS stub with given gRPC communication channel
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)

            # Get the list of available projects.
            # Maybe not recommended to use this if there are 100+ projects.
            # This is here for simplicity, please examine the method's source code to how
            # to use a project stream.
            projects = Rh.GetProjectList(dms_stub, G_CLIENT_ID)

            print('List of Available Projects in DMS')
            print('======================================================')
            for project in projects:
                print(f'- {project["name"]} => {project["id"]}')
            print('======================================================\n')

            # The last project is generally the newest
            last_project = projects[-1]
            print(f'List of all items for last project (Id={last_project['id']})')
            print('======================================================')
            lastItem = ListItems(last_project['id'], dms_stub)
            print('======================================================\n')

            # for simplicty we assume the last item list is an acquisition
            lastItemType = Rh.RhodiumDataModel.ElementType.Name(lastItem.type)
            print(f'Displaying image for "{lastItem.self.name}" (Type={lastItemType}, Id={lastItem.self.element_id})')
            Rh.displayAcquisitionAndWait(lastItem.self.element_id, dms_stub, G_CLIENT_ID, "Latest Image", False, 3000)

    # if a GRPC error occurs anywhere, it will be caught and handled if not already handled.
    except grpc.RpcError as e:
        # a GRPC related error occurred, we handle it here and print an error message.
        Rh.handle_gRPC_error(e)

    # the end of the program unless there were any uncaught errors.
    print("\nProgram end.")


def BasicId(element_id):
    global G_CLIENT_ID
    # create identifier object based on the element id string
    identifier = Rh.RhodiumAcquisition.BasicIdentifier(client_id=G_CLIENT_ID, id=element_id)
    return identifier


def ListItems(element_id, dms_stub, indentLevel=1):
    global G_CLIENT_ID

    # get the item stream for the project
    stream = dms_stub.GetItemStream(BasicId(element_id))

    lastItem = None
    for element in stream:
        lastItem = element
        type_as_string = Rh.RhodiumDataModel.ElementType.Name(element.type)

        indent = '  ' * indentLevel
        element_info = f'{element.self.name} (Type={type_as_string}, Id={element.self.element_id})'

        # if not leaf, likely have children, recurse
        if (element.type != Rh.RhodiumDataModel.ElementType.ELEMENT_LEAF_PLACEABLE
        and element.type != Rh.RhodiumDataModel.ELEMENT_ACQUISITION_ITEM):
            print(f'{indent}+ {element_info}')
            lastItem = ListItems(element.self.element_id, dms_stub, indentLevel+1)
        else:
            print(f'{indent}- {element_info}')

    return lastItem


# This is the part that is executes first when the script is run by itself.
if __name__ == "__main__":
    main()

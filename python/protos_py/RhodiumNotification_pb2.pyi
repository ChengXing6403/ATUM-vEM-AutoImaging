from google.protobuf import empty_pb2 as _empty_pb2
import RhodiumDataModelCommon_pb2 as _RhodiumDataModelCommon_pb2
import RhodiumAcquisition_pb2 as _RhodiumAcquisition_pb2
import RhodiumDataModelCommon_pb2 as _RhodiumDataModelCommon_pb2_1
import RhodiumDataModel_pb2 as _RhodiumDataModel_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class NotificationType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PROJECT_CREATED: _ClassVar[NotificationType]
    PROJECT_MODIFIED: _ClassVar[NotificationType]
    PROJECT_DELETED: _ClassVar[NotificationType]
    PERSPECTIVE_CREATED: _ClassVar[NotificationType]
    PERSPECTIVE_MODIFIED: _ClassVar[NotificationType]
    PLACEABLE_CREATED: _ClassVar[NotificationType]
    PLACEABLE_MODIFIED: _ClassVar[NotificationType]
    ITEM_CREATED: _ClassVar[NotificationType]
    ITEM_MODIFIED: _ClassVar[NotificationType]
    CHANNEL_CREATED: _ClassVar[NotificationType]
    BITMAP_CREATED: _ClassVar[NotificationType]
    BLOCK_CREATED: _ClassVar[NotificationType]
    STRIPE_CREATED: _ClassVar[NotificationType]
    BITMAP_COMPLETED: _ClassVar[NotificationType]
    CHANNEL_STATUS_CHANGED: _ClassVar[NotificationType]
    CHILDREN_ADDED: _ClassVar[NotificationType]
    CORRESPONDENCE_CREATED: _ClassVar[NotificationType]
    CORRESPONDENCE_MODIFIED: _ClassVar[NotificationType]
    CHANNEL_MODIFIED: _ClassVar[NotificationType]
    REGION_CREATED: _ClassVar[NotificationType]
    REGION_MODIFIED: _ClassVar[NotificationType]
    ELEMENT_DELETED: _ClassVar[NotificationType]
    CHILD_ORDER_CHANGED: _ClassVar[NotificationType]
    GEOMETRY_CHANGED: _ClassVar[NotificationType]
    TRANSFORM_CHANGED: _ClassVar[NotificationType]
    METADATA_CHANGED: _ClassVar[NotificationType]
    NAME_CHANGED: _ClassVar[NotificationType]

class HealthStatusType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STATUS_OK: _ClassVar[HealthStatusType]
    STATUS_DATABASE_ERROR: _ClassVar[HealthStatusType]
PROJECT_CREATED: NotificationType
PROJECT_MODIFIED: NotificationType
PROJECT_DELETED: NotificationType
PERSPECTIVE_CREATED: NotificationType
PERSPECTIVE_MODIFIED: NotificationType
PLACEABLE_CREATED: NotificationType
PLACEABLE_MODIFIED: NotificationType
ITEM_CREATED: NotificationType
ITEM_MODIFIED: NotificationType
CHANNEL_CREATED: NotificationType
BITMAP_CREATED: NotificationType
BLOCK_CREATED: NotificationType
STRIPE_CREATED: NotificationType
BITMAP_COMPLETED: NotificationType
CHANNEL_STATUS_CHANGED: NotificationType
CHILDREN_ADDED: NotificationType
CORRESPONDENCE_CREATED: NotificationType
CORRESPONDENCE_MODIFIED: NotificationType
CHANNEL_MODIFIED: NotificationType
REGION_CREATED: NotificationType
REGION_MODIFIED: NotificationType
ELEMENT_DELETED: NotificationType
CHILD_ORDER_CHANGED: NotificationType
GEOMETRY_CHANGED: NotificationType
TRANSFORM_CHANGED: NotificationType
METADATA_CHANGED: NotificationType
NAME_CHANGED: NotificationType
STATUS_OK: HealthStatusType
STATUS_DATABASE_ERROR: HealthStatusType

class NotificationMessage(_message.Message):
    __slots__ = ("source_client", "override_source_client", "type", "element", "element_basics", "element_id", "element_fields", "entity_type", "entity_parent_id", "error_message", "channel", "bitmap", "block", "stripes", "children", "name_modified")
    SOURCE_CLIENT_FIELD_NUMBER: _ClassVar[int]
    OVERRIDE_SOURCE_CLIENT_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_BASICS_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_FIELDS_FIELD_NUMBER: _ClassVar[int]
    ENTITY_TYPE_FIELD_NUMBER: _ClassVar[int]
    ENTITY_PARENT_ID_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_FIELD_NUMBER: _ClassVar[int]
    BITMAP_FIELD_NUMBER: _ClassVar[int]
    BLOCK_FIELD_NUMBER: _ClassVar[int]
    STRIPES_FIELD_NUMBER: _ClassVar[int]
    CHILDREN_FIELD_NUMBER: _ClassVar[int]
    NAME_MODIFIED_FIELD_NUMBER: _ClassVar[int]
    source_client: str
    override_source_client: bool
    type: NotificationType
    element: _RhodiumDataModel_pb2.Element
    element_basics: _RhodiumDataModel_pb2.ElementBasics
    element_id: str
    element_fields: _containers.RepeatedScalarFieldContainer[int]
    entity_type: _RhodiumDataModelCommon_pb2_1.EntityType
    entity_parent_id: str
    error_message: str
    channel: _RhodiumAcquisition_pb2.ChannelDetails
    bitmap: _RhodiumAcquisition_pb2.BitmapDetails
    block: _RhodiumAcquisition_pb2.Block
    stripes: _RhodiumAcquisition_pb2.Stripes
    children: _containers.RepeatedCompositeFieldContainer[CreatedElement]
    name_modified: bool
    def __init__(self, source_client: _Optional[str] = ..., override_source_client: bool = ..., type: _Optional[_Union[NotificationType, str]] = ..., element: _Optional[_Union[_RhodiumDataModel_pb2.Element, _Mapping]] = ..., element_basics: _Optional[_Union[_RhodiumDataModel_pb2.ElementBasics, _Mapping]] = ..., element_id: _Optional[str] = ..., element_fields: _Optional[_Iterable[int]] = ..., entity_type: _Optional[_Union[_RhodiumDataModelCommon_pb2_1.EntityType, str]] = ..., entity_parent_id: _Optional[str] = ..., error_message: _Optional[str] = ..., channel: _Optional[_Union[_RhodiumAcquisition_pb2.ChannelDetails, _Mapping]] = ..., bitmap: _Optional[_Union[_RhodiumAcquisition_pb2.BitmapDetails, _Mapping]] = ..., block: _Optional[_Union[_RhodiumAcquisition_pb2.Block, _Mapping]] = ..., stripes: _Optional[_Union[_RhodiumAcquisition_pb2.Stripes, _Mapping]] = ..., children: _Optional[_Iterable[_Union[CreatedElement, _Mapping]]] = ..., name_modified: bool = ...) -> None: ...

class CreatedElement(_message.Message):
    __slots__ = ("element", "element_id")
    ELEMENT_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    element: _RhodiumDataModel_pb2.ElementBasics
    element_id: str
    def __init__(self, element: _Optional[_Union[_RhodiumDataModel_pb2.ElementBasics, _Mapping]] = ..., element_id: _Optional[str] = ...) -> None: ...

class NotificationMessages(_message.Message):
    __slots__ = ("notifications",)
    NOTIFICATIONS_FIELD_NUMBER: _ClassVar[int]
    notifications: _containers.RepeatedCompositeFieldContainer[NotificationMessage]
    def __init__(self, notifications: _Optional[_Iterable[_Union[NotificationMessage, _Mapping]]] = ...) -> None: ...

class HealthStatus(_message.Message):
    __slots__ = ("status",)
    STATUS_FIELD_NUMBER: _ClassVar[int]
    status: HealthStatusType
    def __init__(self, status: _Optional[_Union[HealthStatusType, str]] = ...) -> None: ...

from google.protobuf import empty_pb2 as _empty_pb2
import RhodiumAcquisition_pb2 as _RhodiumAcquisition_pb2
import RhodiumDataModelCommon_pb2 as _RhodiumDataModelCommon_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ElementType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ELEMENT_ERROR: _ClassVar[ElementType]
    ELEMENT_PROJECT: _ClassVar[ElementType]
    ELEMENT_PERSPECTIVE: _ClassVar[ElementType]
    ELEMENT_GROUP_PLACEABLE: _ClassVar[ElementType]
    ELEMENT_LEAF_PLACEABLE: _ClassVar[ElementType]
    ELEMENT_ACQUISITION_ITEM: _ClassVar[ElementType]
    ELEMENT_Z_STACK_ITEM: _ClassVar[ElementType]
    ELEMENT_SESSION_ITEM: _ClassVar[ElementType]
    ELEMENT_CUT_ITEM: _ClassVar[ElementType]
    ELEMENT_MOSAIC_ITEM: _ClassVar[ElementType]
    ELEMENT_OVERLAP_CORRESPONDENCE: _ClassVar[ElementType]
    ELEMENT_GENERIC_ITEM: _ClassVar[ElementType]
    ELEMENT_DCFI_CONTAINER_ITEM: _ClassVar[ElementType]
    ELEMENT_LEAF_REGION: _ClassVar[ElementType]
    ELEMENT_GROUP_REGION: _ClassVar[ElementType]
    ELEMENT_FIXTURE_ITEM: _ClassVar[ElementType]
ELEMENT_ERROR: ElementType
ELEMENT_PROJECT: ElementType
ELEMENT_PERSPECTIVE: ElementType
ELEMENT_GROUP_PLACEABLE: ElementType
ELEMENT_LEAF_PLACEABLE: ElementType
ELEMENT_ACQUISITION_ITEM: ElementType
ELEMENT_Z_STACK_ITEM: ElementType
ELEMENT_SESSION_ITEM: ElementType
ELEMENT_CUT_ITEM: ElementType
ELEMENT_MOSAIC_ITEM: ElementType
ELEMENT_OVERLAP_CORRESPONDENCE: ElementType
ELEMENT_GENERIC_ITEM: ElementType
ELEMENT_DCFI_CONTAINER_ITEM: ElementType
ELEMENT_LEAF_REGION: ElementType
ELEMENT_GROUP_REGION: ElementType
ELEMENT_FIXTURE_ITEM: ElementType

class ServerDetails(_message.Message):
    __slots__ = ("major_version", "minor_version", "build_version", "minimum_block_size", "maximum_block_size", "maximum_block_byte_size")
    MAJOR_VERSION_FIELD_NUMBER: _ClassVar[int]
    MINOR_VERSION_FIELD_NUMBER: _ClassVar[int]
    BUILD_VERSION_FIELD_NUMBER: _ClassVar[int]
    MINIMUM_BLOCK_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAXIMUM_BLOCK_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAXIMUM_BLOCK_BYTE_SIZE_FIELD_NUMBER: _ClassVar[int]
    major_version: int
    minor_version: int
    build_version: float
    minimum_block_size: int
    maximum_block_size: int
    maximum_block_byte_size: int
    def __init__(self, major_version: _Optional[int] = ..., minor_version: _Optional[int] = ..., build_version: _Optional[float] = ..., minimum_block_size: _Optional[int] = ..., maximum_block_size: _Optional[int] = ..., maximum_block_byte_size: _Optional[int] = ...) -> None: ...

class ElementIdentifier(_message.Message):
    __slots__ = ("name", "element_id")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    name: str
    element_id: str
    def __init__(self, name: _Optional[str] = ..., element_id: _Optional[str] = ...) -> None: ...

class ElementIdentifiers(_message.Message):
    __slots__ = ("elements",)
    ELEMENTS_FIELD_NUMBER: _ClassVar[int]
    elements: _containers.RepeatedCompositeFieldContainer[ElementIdentifier]
    def __init__(self, elements: _Optional[_Iterable[_Union[ElementIdentifier, _Mapping]]] = ...) -> None: ...

class Element(_message.Message):
    __slots__ = ("self", "type", "parent_id", "json_metadata", "child_order", "error_message", "placeable", "acquisition", "z_stack", "session", "mosaic", "overlap_correspondence", "generic_item", "dcfi_container", "region", "fixture")
    SELF_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    PARENT_ID_FIELD_NUMBER: _ClassVar[int]
    JSON_METADATA_FIELD_NUMBER: _ClassVar[int]
    CHILD_ORDER_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    PLACEABLE_FIELD_NUMBER: _ClassVar[int]
    ACQUISITION_FIELD_NUMBER: _ClassVar[int]
    Z_STACK_FIELD_NUMBER: _ClassVar[int]
    SESSION_FIELD_NUMBER: _ClassVar[int]
    MOSAIC_FIELD_NUMBER: _ClassVar[int]
    OVERLAP_CORRESPONDENCE_FIELD_NUMBER: _ClassVar[int]
    GENERIC_ITEM_FIELD_NUMBER: _ClassVar[int]
    DCFI_CONTAINER_FIELD_NUMBER: _ClassVar[int]
    REGION_FIELD_NUMBER: _ClassVar[int]
    FIXTURE_FIELD_NUMBER: _ClassVar[int]
    self: ElementIdentifier
    type: ElementType
    parent_id: str
    json_metadata: str
    child_order: int
    error_message: str
    placeable: Placeable
    acquisition: AcquisitionItemDetails
    z_stack: ZStackItem
    session: SessionItem
    mosaic: MosaicItem
    overlap_correspondence: OverlapCorrespondence
    generic_item: GenericItem
    dcfi_container: DcfiContainerItem
    region: Region
    fixture: FixtureItem
    def __init__(self, self_: _Optional[_Union[ElementIdentifier, _Mapping]] = ..., type: _Optional[_Union[ElementType, str]] = ..., parent_id: _Optional[str] = ..., json_metadata: _Optional[str] = ..., child_order: _Optional[int] = ..., error_message: _Optional[str] = ..., placeable: _Optional[_Union[Placeable, _Mapping]] = ..., acquisition: _Optional[_Union[AcquisitionItemDetails, _Mapping]] = ..., z_stack: _Optional[_Union[ZStackItem, _Mapping]] = ..., session: _Optional[_Union[SessionItem, _Mapping]] = ..., mosaic: _Optional[_Union[MosaicItem, _Mapping]] = ..., overlap_correspondence: _Optional[_Union[OverlapCorrespondence, _Mapping]] = ..., generic_item: _Optional[_Union[GenericItem, _Mapping]] = ..., dcfi_container: _Optional[_Union[DcfiContainerItem, _Mapping]] = ..., region: _Optional[_Union[Region, _Mapping]] = ..., fixture: _Optional[_Union[FixtureItem, _Mapping]] = ...) -> None: ...

class ElementBasics(_message.Message):
    __slots__ = ("client_id", "name", "parent_id", "type", "json_metadata", "child_order", "placeable", "acquisition", "z_stack", "session", "mosaic", "overlap_correspondence", "generic", "dcfi_container", "region", "fixture")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    PARENT_ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    JSON_METADATA_FIELD_NUMBER: _ClassVar[int]
    CHILD_ORDER_FIELD_NUMBER: _ClassVar[int]
    PLACEABLE_FIELD_NUMBER: _ClassVar[int]
    ACQUISITION_FIELD_NUMBER: _ClassVar[int]
    Z_STACK_FIELD_NUMBER: _ClassVar[int]
    SESSION_FIELD_NUMBER: _ClassVar[int]
    MOSAIC_FIELD_NUMBER: _ClassVar[int]
    OVERLAP_CORRESPONDENCE_FIELD_NUMBER: _ClassVar[int]
    GENERIC_FIELD_NUMBER: _ClassVar[int]
    DCFI_CONTAINER_FIELD_NUMBER: _ClassVar[int]
    REGION_FIELD_NUMBER: _ClassVar[int]
    FIXTURE_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    name: str
    parent_id: str
    type: ElementType
    json_metadata: str
    child_order: int
    placeable: Placeable
    acquisition: AcquisitionItemBasics
    z_stack: ZStackItem
    session: SessionItem
    mosaic: MosaicItem
    overlap_correspondence: OverlapCorrespondence
    generic: GenericItem
    dcfi_container: DcfiContainerItem
    region: Region
    fixture: FixtureItem
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., name: _Optional[str] = ..., parent_id: _Optional[str] = ..., type: _Optional[_Union[ElementType, str]] = ..., json_metadata: _Optional[str] = ..., child_order: _Optional[int] = ..., placeable: _Optional[_Union[Placeable, _Mapping]] = ..., acquisition: _Optional[_Union[AcquisitionItemBasics, _Mapping]] = ..., z_stack: _Optional[_Union[ZStackItem, _Mapping]] = ..., session: _Optional[_Union[SessionItem, _Mapping]] = ..., mosaic: _Optional[_Union[MosaicItem, _Mapping]] = ..., overlap_correspondence: _Optional[_Union[OverlapCorrespondence, _Mapping]] = ..., generic: _Optional[_Union[GenericItem, _Mapping]] = ..., dcfi_container: _Optional[_Union[DcfiContainerItem, _Mapping]] = ..., region: _Optional[_Union[Region, _Mapping]] = ..., fixture: _Optional[_Union[FixtureItem, _Mapping]] = ...) -> None: ...

class ItemIdentifier(_message.Message):
    __slots__ = ("item", "item_type")
    ITEM_FIELD_NUMBER: _ClassVar[int]
    ITEM_TYPE_FIELD_NUMBER: _ClassVar[int]
    item: ElementIdentifier
    item_type: ElementType
    def __init__(self, item: _Optional[_Union[ElementIdentifier, _Mapping]] = ..., item_type: _Optional[_Union[ElementType, str]] = ...) -> None: ...

class PlaceableIdentifier(_message.Message):
    __slots__ = ("placeable", "placeable_type")
    PLACEABLE_FIELD_NUMBER: _ClassVar[int]
    PLACEABLE_TYPE_FIELD_NUMBER: _ClassVar[int]
    placeable: ElementIdentifier
    placeable_type: ElementType
    def __init__(self, placeable: _Optional[_Union[ElementIdentifier, _Mapping]] = ..., placeable_type: _Optional[_Union[ElementType, str]] = ...) -> None: ...

class CorrespondenceIdentifier(_message.Message):
    __slots__ = ("correspondence", "correspondence_type")
    CORRESPONDENCE_FIELD_NUMBER: _ClassVar[int]
    CORRESPONDENCE_TYPE_FIELD_NUMBER: _ClassVar[int]
    correspondence: ElementIdentifier
    correspondence_type: ElementType
    def __init__(self, correspondence: _Optional[_Union[ElementIdentifier, _Mapping]] = ..., correspondence_type: _Optional[_Union[ElementType, str]] = ...) -> None: ...

class Placeable(_message.Message):
    __slots__ = ("represents_id", "placement_transform")
    REPRESENTS_ID_FIELD_NUMBER: _ClassVar[int]
    PLACEMENT_TRANSFORM_FIELD_NUMBER: _ClassVar[int]
    represents_id: str
    placement_transform: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, represents_id: _Optional[str] = ..., placement_transform: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

class ElementUpdate(_message.Message):
    __slots__ = ("client_id", "element_id", "name", "placement_transform", "json_metadata", "child_order", "geometry")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    PLACEMENT_TRANSFORM_FIELD_NUMBER: _ClassVar[int]
    JSON_METADATA_FIELD_NUMBER: _ClassVar[int]
    CHILD_ORDER_FIELD_NUMBER: _ClassVar[int]
    GEOMETRY_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    element_id: str
    name: str
    placement_transform: _RhodiumDataModelCommon_pb2.Transform
    json_metadata: str
    child_order: int
    geometry: _RhodiumDataModelCommon_pb2.Geometry
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., element_id: _Optional[str] = ..., name: _Optional[str] = ..., placement_transform: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ..., json_metadata: _Optional[str] = ..., child_order: _Optional[int] = ..., geometry: _Optional[_Union[_RhodiumDataModelCommon_pb2.Geometry, _Mapping]] = ...) -> None: ...

class AcquisitionItemDetails(_message.Message):
    __slots__ = ("default_placement", "channel_ids")
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_IDS_FIELD_NUMBER: _ClassVar[int]
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    channel_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ..., channel_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class AcquisitionItemBasics(_message.Message):
    __slots__ = ("default_placement",)
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

class ZStackItem(_message.Message):
    __slots__ = ("default_placement",)
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

class MosaicItem(_message.Message):
    __slots__ = ("default_placement",)
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

class SessionItem(_message.Message):
    __slots__ = ("system_identifier", "default_placement")
    SYSTEM_IDENTIFIER_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    system_identifier: str
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, system_identifier: _Optional[str] = ..., default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

class OverlapCorrespondence(_message.Message):
    __slots__ = ("origin_id", "destination_id")
    ORIGIN_ID_FIELD_NUMBER: _ClassVar[int]
    DESTINATION_ID_FIELD_NUMBER: _ClassVar[int]
    origin_id: str
    destination_id: str
    def __init__(self, origin_id: _Optional[str] = ..., destination_id: _Optional[str] = ...) -> None: ...

class GenericItem(_message.Message):
    __slots__ = ("default_placement",)
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

class DcfiContainerItem(_message.Message):
    __slots__ = ("frame_count",)
    FRAME_COUNT_FIELD_NUMBER: _ClassVar[int]
    frame_count: int
    def __init__(self, frame_count: _Optional[int] = ...) -> None: ...

class Region(_message.Message):
    __slots__ = ("placement", "type", "geometry")
    PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    GEOMETRY_FIELD_NUMBER: _ClassVar[int]
    placement: _RhodiumDataModelCommon_pb2.Transform
    type: _RhodiumDataModelCommon_pb2.RegionType
    geometry: _RhodiumDataModelCommon_pb2.Geometry
    def __init__(self, placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ..., type: _Optional[_Union[_RhodiumDataModelCommon_pb2.RegionType, str]] = ..., geometry: _Optional[_Union[_RhodiumDataModelCommon_pb2.Geometry, _Mapping]] = ...) -> None: ...

class FixtureItem(_message.Message):
    __slots__ = ("default_placement",)
    DEFAULT_PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    default_placement: _RhodiumDataModelCommon_pb2.Transform
    def __init__(self, default_placement: _Optional[_Union[_RhodiumDataModelCommon_pb2.Transform, _Mapping]] = ...) -> None: ...

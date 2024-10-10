from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class EntityType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ENTITY_ERROR: _ClassVar[EntityType]
    ENTITY_CHANNEL: _ClassVar[EntityType]
    ENTITY_BITMAP: _ClassVar[EntityType]
    ENTITY_BLOCK: _ClassVar[EntityType]
    ENTITY_STRIPE: _ClassVar[EntityType]

class ChannelStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CHANNEL_ERROR: _ClassVar[ChannelStatus]
    CHANNEL_ORIGINAL_INCOMPLETE: _ClassVar[ChannelStatus]
    CHANNEL_ORIGINAL_COMPLETE: _ClassVar[ChannelStatus]
    CHANNEL_PYRAMIDS_BUILDING: _ClassVar[ChannelStatus]
    CHANNEL_PYRAMIDS_BUILT: _ClassVar[ChannelStatus]

class PixelType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    Unknown: _ClassVar[PixelType]
    INT8: _ClassVar[PixelType]
    INT16: _ClassVar[PixelType]
    RGB24: _ClassVar[PixelType]
    BGR24: _ClassVar[PixelType]
    RGBA32: _ClassVar[PixelType]
    ABGR32: _ClassVar[PixelType]
    RGB16: _ClassVar[PixelType]
    BGR16: _ClassVar[PixelType]

class ResponseStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FAIL: _ClassVar[ResponseStatus]
    SUCCESS: _ClassVar[ResponseStatus]

class GeometryType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    GEOMETRY_TYPE_ERROR: _ClassVar[GeometryType]
    GEOMETRY_TYPE_RECTANGLE: _ClassVar[GeometryType]
    GEOMETRY_TYPE_OVAL: _ClassVar[GeometryType]
    GEOMETRY_TYPE_PARALLELOGRAM: _ClassVar[GeometryType]
    GEOMETRY_TYPE_TRAPEZOID: _ClassVar[GeometryType]
    GEOMETRY_TYPE_POINT: _ClassVar[GeometryType]
    GEOMETRY_TYPE_SINGLECONTOURPOLYGON: _ClassVar[GeometryType]

class RegionType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    REGION_TYPE_ERROR: _ClassVar[RegionType]
    REGION_TYPE_GROUP: _ClassVar[RegionType]
    REGION_TYPE_ATLAS2D: _ClassVar[RegionType]
    REGION_TYPE_VOLUTOME: _ClassVar[RegionType]
    REGION_TYPE_ANNOTATION: _ClassVar[RegionType]
ENTITY_ERROR: EntityType
ENTITY_CHANNEL: EntityType
ENTITY_BITMAP: EntityType
ENTITY_BLOCK: EntityType
ENTITY_STRIPE: EntityType
CHANNEL_ERROR: ChannelStatus
CHANNEL_ORIGINAL_INCOMPLETE: ChannelStatus
CHANNEL_ORIGINAL_COMPLETE: ChannelStatus
CHANNEL_PYRAMIDS_BUILDING: ChannelStatus
CHANNEL_PYRAMIDS_BUILT: ChannelStatus
Unknown: PixelType
INT8: PixelType
INT16: PixelType
RGB24: PixelType
BGR24: PixelType
RGBA32: PixelType
ABGR32: PixelType
RGB16: PixelType
BGR16: PixelType
FAIL: ResponseStatus
SUCCESS: ResponseStatus
GEOMETRY_TYPE_ERROR: GeometryType
GEOMETRY_TYPE_RECTANGLE: GeometryType
GEOMETRY_TYPE_OVAL: GeometryType
GEOMETRY_TYPE_PARALLELOGRAM: GeometryType
GEOMETRY_TYPE_TRAPEZOID: GeometryType
GEOMETRY_TYPE_POINT: GeometryType
GEOMETRY_TYPE_SINGLECONTOURPOLYGON: GeometryType
REGION_TYPE_ERROR: RegionType
REGION_TYPE_GROUP: RegionType
REGION_TYPE_ATLAS2D: RegionType
REGION_TYPE_VOLUTOME: RegionType
REGION_TYPE_ANNOTATION: RegionType

class BasicResponse(_message.Message):
    __slots__ = ("status", "message")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    status: ResponseStatus
    message: str
    def __init__(self, status: _Optional[_Union[ResponseStatus, str]] = ..., message: _Optional[str] = ...) -> None: ...

class CreateResponse(_message.Message):
    __slots__ = ("status", "element_id", "message")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    status: ResponseStatus
    element_id: str
    message: str
    def __init__(self, status: _Optional[_Union[ResponseStatus, str]] = ..., element_id: _Optional[str] = ..., message: _Optional[str] = ...) -> None: ...

class Transform(_message.Message):
    __slots__ = ("guid", "matrix_values")
    GUID_FIELD_NUMBER: _ClassVar[int]
    MATRIX_VALUES_FIELD_NUMBER: _ClassVar[int]
    guid: str
    matrix_values: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, guid: _Optional[str] = ..., matrix_values: _Optional[_Iterable[float]] = ...) -> None: ...

class ClientIdentity(_message.Message):
    __slots__ = ("uid", "version")
    UID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    uid: str
    version: str
    def __init__(self, uid: _Optional[str] = ..., version: _Optional[str] = ...) -> None: ...

class Vertex2(_message.Message):
    __slots__ = ("x", "y")
    X_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    x: float
    y: float
    def __init__(self, x: _Optional[float] = ..., y: _Optional[float] = ...) -> None: ...

class WidthHeightDetails(_message.Message):
    __slots__ = ("width", "height")
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    width: float
    height: float
    def __init__(self, width: _Optional[float] = ..., height: _Optional[float] = ...) -> None: ...

class ParallelogramDetails(_message.Message):
    __slots__ = ("width", "height", "offset")
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    width: float
    height: float
    offset: float
    def __init__(self, width: _Optional[float] = ..., height: _Optional[float] = ..., offset: _Optional[float] = ...) -> None: ...

class TrapezoidDetails(_message.Message):
    __slots__ = ("top_width", "bottom_width", "height")
    TOP_WIDTH_FIELD_NUMBER: _ClassVar[int]
    BOTTOM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    top_width: float
    bottom_width: float
    height: float
    def __init__(self, top_width: _Optional[float] = ..., bottom_width: _Optional[float] = ..., height: _Optional[float] = ...) -> None: ...

class SingleContourPolygon(_message.Message):
    __slots__ = ("vertices",)
    VERTICES_FIELD_NUMBER: _ClassVar[int]
    vertices: _containers.RepeatedCompositeFieldContainer[Vertex2]
    def __init__(self, vertices: _Optional[_Iterable[_Union[Vertex2, _Mapping]]] = ...) -> None: ...

class Geometry(_message.Message):
    __slots__ = ("id", "type", "width_height", "parallelogram", "trapezoid", "single_contour_polygon")
    ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    WIDTH_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    PARALLELOGRAM_FIELD_NUMBER: _ClassVar[int]
    TRAPEZOID_FIELD_NUMBER: _ClassVar[int]
    SINGLE_CONTOUR_POLYGON_FIELD_NUMBER: _ClassVar[int]
    id: str
    type: GeometryType
    width_height: WidthHeightDetails
    parallelogram: ParallelogramDetails
    trapezoid: TrapezoidDetails
    single_contour_polygon: SingleContourPolygon
    def __init__(self, id: _Optional[str] = ..., type: _Optional[_Union[GeometryType, str]] = ..., width_height: _Optional[_Union[WidthHeightDetails, _Mapping]] = ..., parallelogram: _Optional[_Union[ParallelogramDetails, _Mapping]] = ..., trapezoid: _Optional[_Union[TrapezoidDetails, _Mapping]] = ..., single_contour_polygon: _Optional[_Union[SingleContourPolygon, _Mapping]] = ...) -> None: ...

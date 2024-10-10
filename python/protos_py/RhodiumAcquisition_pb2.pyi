from google.protobuf import timestamp_pb2 as _timestamp_pb2
import RhodiumDataModelCommon_pb2 as _RhodiumDataModelCommon_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union
from RhodiumDataModelCommon_pb2 import BasicResponse as BasicResponse
from RhodiumDataModelCommon_pb2 import CreateResponse as CreateResponse
from RhodiumDataModelCommon_pb2 import Transform as Transform
from RhodiumDataModelCommon_pb2 import ClientIdentity as ClientIdentity
from RhodiumDataModelCommon_pb2 import Vertex2 as Vertex2
from RhodiumDataModelCommon_pb2 import WidthHeightDetails as WidthHeightDetails
from RhodiumDataModelCommon_pb2 import ParallelogramDetails as ParallelogramDetails
from RhodiumDataModelCommon_pb2 import TrapezoidDetails as TrapezoidDetails
from RhodiumDataModelCommon_pb2 import SingleContourPolygon as SingleContourPolygon
from RhodiumDataModelCommon_pb2 import Geometry as Geometry
from RhodiumDataModelCommon_pb2 import EntityType as EntityType
from RhodiumDataModelCommon_pb2 import ChannelStatus as ChannelStatus
from RhodiumDataModelCommon_pb2 import PixelType as PixelType
from RhodiumDataModelCommon_pb2 import ResponseStatus as ResponseStatus
from RhodiumDataModelCommon_pb2 import GeometryType as GeometryType
from RhodiumDataModelCommon_pb2 import RegionType as RegionType

DESCRIPTOR: _descriptor.FileDescriptor
ENTITY_ERROR: _RhodiumDataModelCommon_pb2.EntityType
ENTITY_CHANNEL: _RhodiumDataModelCommon_pb2.EntityType
ENTITY_BITMAP: _RhodiumDataModelCommon_pb2.EntityType
ENTITY_BLOCK: _RhodiumDataModelCommon_pb2.EntityType
ENTITY_STRIPE: _RhodiumDataModelCommon_pb2.EntityType
CHANNEL_ERROR: _RhodiumDataModelCommon_pb2.ChannelStatus
CHANNEL_ORIGINAL_INCOMPLETE: _RhodiumDataModelCommon_pb2.ChannelStatus
CHANNEL_ORIGINAL_COMPLETE: _RhodiumDataModelCommon_pb2.ChannelStatus
CHANNEL_PYRAMIDS_BUILDING: _RhodiumDataModelCommon_pb2.ChannelStatus
CHANNEL_PYRAMIDS_BUILT: _RhodiumDataModelCommon_pb2.ChannelStatus
Unknown: _RhodiumDataModelCommon_pb2.PixelType
INT8: _RhodiumDataModelCommon_pb2.PixelType
INT16: _RhodiumDataModelCommon_pb2.PixelType
RGB24: _RhodiumDataModelCommon_pb2.PixelType
BGR24: _RhodiumDataModelCommon_pb2.PixelType
RGBA32: _RhodiumDataModelCommon_pb2.PixelType
ABGR32: _RhodiumDataModelCommon_pb2.PixelType
RGB16: _RhodiumDataModelCommon_pb2.PixelType
BGR16: _RhodiumDataModelCommon_pb2.PixelType
FAIL: _RhodiumDataModelCommon_pb2.ResponseStatus
SUCCESS: _RhodiumDataModelCommon_pb2.ResponseStatus
GEOMETRY_TYPE_ERROR: _RhodiumDataModelCommon_pb2.GeometryType
GEOMETRY_TYPE_RECTANGLE: _RhodiumDataModelCommon_pb2.GeometryType
GEOMETRY_TYPE_OVAL: _RhodiumDataModelCommon_pb2.GeometryType
GEOMETRY_TYPE_PARALLELOGRAM: _RhodiumDataModelCommon_pb2.GeometryType
GEOMETRY_TYPE_TRAPEZOID: _RhodiumDataModelCommon_pb2.GeometryType
GEOMETRY_TYPE_POINT: _RhodiumDataModelCommon_pb2.GeometryType
GEOMETRY_TYPE_SINGLECONTOURPOLYGON: _RhodiumDataModelCommon_pb2.GeometryType
REGION_TYPE_ERROR: _RhodiumDataModelCommon_pb2.RegionType
REGION_TYPE_GROUP: _RhodiumDataModelCommon_pb2.RegionType
REGION_TYPE_ATLAS2D: _RhodiumDataModelCommon_pb2.RegionType
REGION_TYPE_VOLUTOME: _RhodiumDataModelCommon_pb2.RegionType
REGION_TYPE_ANNOTATION: _RhodiumDataModelCommon_pb2.RegionType

class BasicIdentifier(_message.Message):
    __slots__ = ("client_id", "id")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    id: str
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., id: _Optional[str] = ...) -> None: ...

class BasicIdentifiers(_message.Message):
    __slots__ = ("client_id", "id")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    id: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., id: _Optional[_Iterable[str]] = ...) -> None: ...

class ChannelRequest(_message.Message):
    __slots__ = ("client_id", "acquisition_id", "channel")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    ACQUISITION_ID_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    acquisition_id: str
    channel: ChannelBasics
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., acquisition_id: _Optional[str] = ..., channel: _Optional[_Union[ChannelBasics, _Mapping]] = ...) -> None: ...

class BitmapRequest(_message.Message):
    __slots__ = ("client_id", "channel_id", "details", "pyramid_level")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_ID_FIELD_NUMBER: _ClassVar[int]
    DETAILS_FIELD_NUMBER: _ClassVar[int]
    PYRAMID_LEVEL_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    channel_id: str
    details: BitmapBasics
    pyramid_level: int
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., channel_id: _Optional[str] = ..., details: _Optional[_Union[BitmapBasics, _Mapping]] = ..., pyramid_level: _Optional[int] = ...) -> None: ...

class BlockUploadRequest(_message.Message):
    __slots__ = ("client_id", "bitmap_id", "block")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    BITMAP_ID_FIELD_NUMBER: _ClassVar[int]
    BLOCK_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    bitmap_id: str
    block: Block
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., bitmap_id: _Optional[str] = ..., block: _Optional[_Union[Block, _Mapping]] = ...) -> None: ...

class BlockDownloadRequest(_message.Message):
    __slots__ = ("client_id", "bitmap_id", "start_x", "start_y", "pixel_count_x", "pixel_count_y")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    BITMAP_ID_FIELD_NUMBER: _ClassVar[int]
    START_X_FIELD_NUMBER: _ClassVar[int]
    START_Y_FIELD_NUMBER: _ClassVar[int]
    PIXEL_COUNT_X_FIELD_NUMBER: _ClassVar[int]
    PIXEL_COUNT_Y_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    bitmap_id: str
    start_x: int
    start_y: int
    pixel_count_x: int
    pixel_count_y: int
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., bitmap_id: _Optional[str] = ..., start_x: _Optional[int] = ..., start_y: _Optional[int] = ..., pixel_count_x: _Optional[int] = ..., pixel_count_y: _Optional[int] = ...) -> None: ...

class BitmapBasics(_message.Message):
    __slots__ = ("pixel_count_x", "pixel_count_y", "pixel_type", "zero_is_invalid")
    PIXEL_COUNT_X_FIELD_NUMBER: _ClassVar[int]
    PIXEL_COUNT_Y_FIELD_NUMBER: _ClassVar[int]
    PIXEL_TYPE_FIELD_NUMBER: _ClassVar[int]
    ZERO_IS_INVALID_FIELD_NUMBER: _ClassVar[int]
    pixel_count_x: int
    pixel_count_y: int
    pixel_type: _RhodiumDataModelCommon_pb2.PixelType
    zero_is_invalid: bool
    def __init__(self, pixel_count_x: _Optional[int] = ..., pixel_count_y: _Optional[int] = ..., pixel_type: _Optional[_Union[_RhodiumDataModelCommon_pb2.PixelType, str]] = ..., zero_is_invalid: bool = ...) -> None: ...

class BitmapDetails(_message.Message):
    __slots__ = ("bitmap_id", "details", "pyramid_level", "upload_complete", "block_size")
    BITMAP_ID_FIELD_NUMBER: _ClassVar[int]
    DETAILS_FIELD_NUMBER: _ClassVar[int]
    PYRAMID_LEVEL_FIELD_NUMBER: _ClassVar[int]
    UPLOAD_COMPLETE_FIELD_NUMBER: _ClassVar[int]
    BLOCK_SIZE_FIELD_NUMBER: _ClassVar[int]
    bitmap_id: str
    details: BitmapBasics
    pyramid_level: int
    upload_complete: bool
    block_size: int
    def __init__(self, bitmap_id: _Optional[str] = ..., details: _Optional[_Union[BitmapBasics, _Mapping]] = ..., pyramid_level: _Optional[int] = ..., upload_complete: bool = ..., block_size: _Optional[int] = ...) -> None: ...

class LineStart(_message.Message):
    __slots__ = ("timestamp", "line_start")
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    LINE_START_FIELD_NUMBER: _ClassVar[int]
    timestamp: _timestamp_pb2.Timestamp
    line_start: int
    def __init__(self, timestamp: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., line_start: _Optional[int] = ...) -> None: ...

class ChannelBasics(_message.Message):
    __slots__ = ("sensor_type", "block_size", "base_details", "json_metadata")
    SENSOR_TYPE_FIELD_NUMBER: _ClassVar[int]
    BLOCK_SIZE_FIELD_NUMBER: _ClassVar[int]
    BASE_DETAILS_FIELD_NUMBER: _ClassVar[int]
    JSON_METADATA_FIELD_NUMBER: _ClassVar[int]
    sensor_type: str
    block_size: int
    base_details: BitmapBasics
    json_metadata: str
    def __init__(self, sensor_type: _Optional[str] = ..., block_size: _Optional[int] = ..., base_details: _Optional[_Union[BitmapBasics, _Mapping]] = ..., json_metadata: _Optional[str] = ...) -> None: ...

class ChannelDetails(_message.Message):
    __slots__ = ("channel_id", "base", "status", "line_starts", "bitmaps")
    CHANNEL_ID_FIELD_NUMBER: _ClassVar[int]
    BASE_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    LINE_STARTS_FIELD_NUMBER: _ClassVar[int]
    BITMAPS_FIELD_NUMBER: _ClassVar[int]
    channel_id: str
    base: ChannelBasics
    status: _RhodiumDataModelCommon_pb2.ChannelStatus
    line_starts: _containers.RepeatedCompositeFieldContainer[LineStart]
    bitmaps: _containers.RepeatedCompositeFieldContainer[BitmapDetails]
    def __init__(self, channel_id: _Optional[str] = ..., base: _Optional[_Union[ChannelBasics, _Mapping]] = ..., status: _Optional[_Union[_RhodiumDataModelCommon_pb2.ChannelStatus, str]] = ..., line_starts: _Optional[_Iterable[_Union[LineStart, _Mapping]]] = ..., bitmaps: _Optional[_Iterable[_Union[BitmapDetails, _Mapping]]] = ...) -> None: ...

class Block(_message.Message):
    __slots__ = ("pixel_count_x", "pixel_count_y", "start_x", "start_y", "pixel_type", "pixel_data")
    PIXEL_COUNT_X_FIELD_NUMBER: _ClassVar[int]
    PIXEL_COUNT_Y_FIELD_NUMBER: _ClassVar[int]
    START_X_FIELD_NUMBER: _ClassVar[int]
    START_Y_FIELD_NUMBER: _ClassVar[int]
    PIXEL_TYPE_FIELD_NUMBER: _ClassVar[int]
    PIXEL_DATA_FIELD_NUMBER: _ClassVar[int]
    pixel_count_x: int
    pixel_count_y: int
    start_x: int
    start_y: int
    pixel_type: _RhodiumDataModelCommon_pb2.PixelType
    pixel_data: bytes
    def __init__(self, pixel_count_x: _Optional[int] = ..., pixel_count_y: _Optional[int] = ..., start_x: _Optional[int] = ..., start_y: _Optional[int] = ..., pixel_type: _Optional[_Union[_RhodiumDataModelCommon_pb2.PixelType, str]] = ..., pixel_data: _Optional[bytes] = ...) -> None: ...

class Stripe(_message.Message):
    __slots__ = ("channel_id", "timestamp", "start_x", "start_y", "pixel_count_x", "pixel_count_y", "pixel_type", "pixel_data", "is_live_stream")
    CHANNEL_ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    START_X_FIELD_NUMBER: _ClassVar[int]
    START_Y_FIELD_NUMBER: _ClassVar[int]
    PIXEL_COUNT_X_FIELD_NUMBER: _ClassVar[int]
    PIXEL_COUNT_Y_FIELD_NUMBER: _ClassVar[int]
    PIXEL_TYPE_FIELD_NUMBER: _ClassVar[int]
    PIXEL_DATA_FIELD_NUMBER: _ClassVar[int]
    IS_LIVE_STREAM_FIELD_NUMBER: _ClassVar[int]
    channel_id: str
    timestamp: _timestamp_pb2.Timestamp
    start_x: int
    start_y: int
    pixel_count_x: int
    pixel_count_y: int
    pixel_type: _RhodiumDataModelCommon_pb2.PixelType
    pixel_data: bytes
    is_live_stream: bool
    def __init__(self, channel_id: _Optional[str] = ..., timestamp: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., start_x: _Optional[int] = ..., start_y: _Optional[int] = ..., pixel_count_x: _Optional[int] = ..., pixel_count_y: _Optional[int] = ..., pixel_type: _Optional[_Union[_RhodiumDataModelCommon_pb2.PixelType, str]] = ..., pixel_data: _Optional[bytes] = ..., is_live_stream: bool = ...) -> None: ...

class CompleteRequest(_message.Message):
    __slots__ = ("client_id", "bitmap_id", "from_stripes")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    BITMAP_ID_FIELD_NUMBER: _ClassVar[int]
    FROM_STRIPES_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    bitmap_id: str
    from_stripes: bool
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., bitmap_id: _Optional[str] = ..., from_stripes: bool = ...) -> None: ...

class Stripes(_message.Message):
    __slots__ = ("stripes",)
    STRIPES_FIELD_NUMBER: _ClassVar[int]
    stripes: _containers.RepeatedCompositeFieldContainer[Stripe]
    def __init__(self, stripes: _Optional[_Iterable[_Union[Stripe, _Mapping]]] = ...) -> None: ...

class ChannelStatusRequest(_message.Message):
    __slots__ = ("client_id", "channel_id", "status")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    client_id: _RhodiumDataModelCommon_pb2.ClientIdentity
    channel_id: str
    status: _RhodiumDataModelCommon_pb2.ChannelStatus
    def __init__(self, client_id: _Optional[_Union[_RhodiumDataModelCommon_pb2.ClientIdentity, _Mapping]] = ..., channel_id: _Optional[str] = ..., status: _Optional[_Union[_RhodiumDataModelCommon_pb2.ChannelStatus, str]] = ...) -> None: ...

class ChannelBitmapPair(_message.Message):
    __slots__ = ("channel_id", "bitmap_id")
    CHANNEL_ID_FIELD_NUMBER: _ClassVar[int]
    BITMAP_ID_FIELD_NUMBER: _ClassVar[int]
    channel_id: str
    bitmap_id: str
    def __init__(self, channel_id: _Optional[str] = ..., bitmap_id: _Optional[str] = ...) -> None: ...

class ChannelBitmapPairs(_message.Message):
    __slots__ = ("pairs",)
    PAIRS_FIELD_NUMBER: _ClassVar[int]
    pairs: _containers.RepeatedCompositeFieldContainer[ChannelBitmapPair]
    def __init__(self, pairs: _Optional[_Iterable[_Union[ChannelBitmapPair, _Mapping]]] = ...) -> None: ...

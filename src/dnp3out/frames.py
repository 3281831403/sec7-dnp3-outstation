"""DNP3 link/transport/application decoding for a substation outstation.

A frame arrives as ``05 64 len control destination source crc`` followed by
blocks of at most sixteen bytes, each block carrying its own CRC.  The first
user octet is the transport header (FIR, FIN, sequence); the remaining octets
form the application PDU.  The outstation answers reads and enforces
select-before-operate for control points.
"""

from __future__ import annotations

from dataclasses import dataclass, field

START = b"\x05\x64"
HEADER_BYTES = 10
BLOCK = 16
CROB = 11
OBJECT_SIZES = {(12, 1): CROB, (30, 1): 5}
FIR = 0x80
FIN = 0x40

READ = 0x01
SELECT = 0x03
OPERATE = 0x04
DIRECT_OPERATE = 0x05

STATUS_OK = 0x00
STATUS_NO_SELECT = 0x02
STATUS_BAD_CODE = 0x03
STATUS_UNSUPPORTED = 0x01


class LinkError(ValueError):
    """Raised when a link layer frame is unusable."""


class TransportError(ValueError):
    """Raised when transport fragments cannot be reassembled."""


class ApplicationError(ValueError):
    """Raised when an application PDU cannot be decoded."""


class ControlFormatError(ApplicationError):
    """Raised when a control request's object data does not match its indexes."""


@dataclass(frozen=True)
class LinkFrame:
    control: int
    destination: int
    source: int
    data: bytes


@dataclass(frozen=True)
class TransportSegment:
    fir: bool
    fin: bool
    sequence: int
    payload: bytes


@dataclass(frozen=True)
class ObjectHeader:
    group: int
    variation: int
    qualifier: int
    start: int
    stop: int
    indices: tuple
    data: bytes = b""


@dataclass(frozen=True)
class Apdu:
    control: int
    function: int
    objects: tuple


@dataclass(frozen=True)
class Response:
    function: int = 0
    status: int | None = None
    points: tuple = ()
    dropped: bool = False
    pending: bool = False
    reason: str = ""


@dataclass
class Outstation:
    values: dict = field(default_factory=dict)
    binary: dict = field(default_factory=dict)
    selects: dict = field(default_factory=dict)
    assembly: list = field(default_factory=list)


def _as_bytes(data, error):
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    raise error("value must be bytes")


def crc16(data):
    """CRC-16/DNP: reflected polynomial 0xA6BC, zero seed, inverted result."""
    raw = _as_bytes(data, LinkError)
    crc = 0x0000
    for byte in raw:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA6BC
            else:
                crc >>= 1
    return crc ^ 0xFFFF


def parse_link(frame):
    """Decode one complete link layer frame and verify every CRC."""
    raw = _as_bytes(frame, LinkError)
    if len(raw) < HEADER_BYTES:
        raise LinkError("frame shorter than the link header")
    if raw[0:2] != START:
        raise LinkError("bad start bytes")
    length = raw[2]
    data_length = length - 5
    if data_length < 0:
        raise LinkError("length field below the header size")
    blocks = (data_length + BLOCK - 1) // BLOCK
    if len(raw) != HEADER_BYTES + data_length + 2 * blocks:
        raise LinkError("frame size does not match the length field")
    stored = int.from_bytes(raw[8:10], "little")
    if stored != crc16(raw[0:8]):
        raise LinkError("bad header crc")
    control = raw[3]
    destination = int.from_bytes(raw[4:6], "little")
    source = int.from_bytes(raw[6:8], "little")
    data = bytearray()
    offset = HEADER_BYTES
    remaining = data_length
    while remaining > 0:
        take = min(BLOCK, remaining)
        block = raw[offset:offset + take]
        stored_block = int.from_bytes(raw[offset + take:offset + take + 2], "little")
        if stored_block != crc16(block):
            raise LinkError("bad data block crc")
        data.extend(block)
        offset += take + 2
        remaining -= take
    return LinkFrame(
        control=control, destination=destination, source=source, data=bytes(data)
    )


def parse_transport(data):
    """Split the transport header from one fragment payload."""
    raw = _as_bytes(data, TransportError)
    if not raw:
        raise TransportError("empty transport segment")
    header = raw[0]
    return TransportSegment(
        fir=bool(header & FIR),
        fin=bool(header & FIN),
        sequence=header & 0x3F,
        payload=raw[1:],
    )


def parse_apdu(payload):
    """Decode the application header and the object headers."""
    raw = _as_bytes(payload, ApplicationError)
    if len(raw) < 2:
        raise ApplicationError("apdu shorter than two octets")
    control = raw[0]
    function = raw[1]
    objects = []
    index = 2
    while index < len(raw):
        if index + 3 > len(raw):
            raise ApplicationError("truncated object header")
        group = raw[index]
        variation = raw[index + 1]
        qualifier = raw[index + 2]
        index += 3
        start = 0
        stop = 0
        indices = ()
        count = 0
        if qualifier == 0x00:
            if index + 2 > len(raw):
                raise ApplicationError("truncated object range")
            start = raw[index]
            stop = raw[index + 1]
            index += 2
            count = stop - start + 1
        elif qualifier == 0x17:
            if index + 1 > len(raw):
                raise ApplicationError("truncated object count")
            count = raw[index]
            index += 1
            if index + count > len(raw):
                raise ApplicationError("truncated object indices")
            indices = tuple(raw[index:index + count])
            index += count
        elif qualifier == 0x06:
            count = 0
        else:
            if function in (SELECT, OPERATE, DIRECT_OPERATE):
                raise ControlFormatError("unsupported qualifier")
            raise ApplicationError("unsupported qualifier")
        size = OBJECT_SIZES.get((group, variation))
        if size is None:
            if function in (SELECT, OPERATE, DIRECT_OPERATE):
                raise ControlFormatError("unsupported object group")
            raise ApplicationError("unsupported object group")
        if function not in (SELECT, OPERATE, DIRECT_OPERATE):
            size = 0
        block = raw[index:index + size * count]
        if len(block) != size * count:
            if function in (SELECT, OPERATE, DIRECT_OPERATE):
                raise ControlFormatError("truncated control object data")
            raise ApplicationError("truncated object data")
        index += size * count
        objects.append(
            ObjectHeader(
                group=group,
                variation=variation,
                qualifier=qualifier,
                start=start,
                stop=stop,
                indices=indices,
                data=block,
            )
        )
    return Apdu(control=control, function=function, objects=tuple(objects))


def read_points(apdu, values):
    """Return the point indexes a read request asks for."""
    if not isinstance(apdu, Apdu):
        raise ApplicationError("read_points needs an apdu")
    if apdu.function != READ:
        raise ApplicationError("not a read request")
    wanted = []
    for header in apdu.objects:
        if header.group != 30 or header.variation != 1:
            raise ApplicationError("unsupported read object")
        if header.qualifier == 0x00:
            wanted.extend(range(header.start, header.stop + 1))
        elif header.qualifier == 0x06:
            wanted.extend(sorted(values))
        else:
            raise ApplicationError("read object needs a range or all objects")
    return tuple(wanted)


def control_points(apdu):
    """Return ``(index, control code)`` pairs of a select or operate request."""
    if not isinstance(apdu, Apdu):
        raise ApplicationError("control_points needs an apdu")
    if apdu.function not in (SELECT, OPERATE, DIRECT_OPERATE):
        raise ApplicationError("not a control request")
    points = []
    for header in apdu.objects:
        if header.group != 12 or header.variation != 1:
            raise ControlFormatError("unsupported control object")
        if header.qualifier == 0x17:
            indices = header.indices
        elif header.qualifier == 0x00:
            indices = tuple(range(header.start, header.stop + 1))
        else:
            raise ControlFormatError("control object needs indexes")
        if len(indices) * CROB != len(header.data):
            raise ControlFormatError("control data does not match the indexes")
        for position, index in enumerate(indices):
            chunk = header.data[position * CROB:(position + 1) * CROB]
            points.append((index, chunk[0]))
    return tuple(points)


def new_outstation(values=None):
    """Create an outstation with the given analog point values."""
    return Outstation(values=dict(values or {}))


def _apply(station, index, code):
    station.binary[index] = 1 if code == 0x01 else 0
    station.values[index] = station.binary[index]


def _reassemble(segment, station):
    if segment.fir:
        station.assembly = [segment]
        if segment.fin:
            payload = b"".join(item.payload for item in station.assembly)
            station.assembly = []
            return payload
        return None
    if not station.assembly:
        raise TransportError("continuation without a start fragment")
    previous = station.assembly[-1]
    expected = (previous.sequence + 1) & 0x3F
    if segment.sequence != expected:
        station.assembly = []
        raise TransportError("fragment sequence gap")
    station.assembly.append(segment)
    if segment.fin:
        payload = b"".join(item.payload for item in station.assembly)
        station.assembly = []
        return payload
    return None


def _read(apdu, station):
    wanted = read_points(apdu, station.values)
    points = tuple(
        (index, station.values[index]) for index in wanted if index in station.values
    )
    complete = all(index in station.values for index in wanted)
    return Response(
        function=READ,
        status=STATUS_OK if complete else STATUS_NO_SELECT,
        points=points,
        reason="read complete" if complete else "some points are unknown",
    )


def _control(apdu, station):
    try:
        points = control_points(apdu)
    except ControlFormatError as error:
        return Response(
            function=apdu.function,
            status=STATUS_BAD_CODE,
            reason=str(error),
        )
    for _index, code in points:
        if code not in (0x01, 0x02):
            return Response(
                function=apdu.function,
                status=STATUS_BAD_CODE,
                reason="invalid control code",
            )
    if apdu.function == SELECT:
        for index, code in points:
            station.selects[index] = code
        return Response(function=SELECT, status=STATUS_OK, reason="selected")
    if apdu.function == OPERATE:
        # Validate every point before touching any state: a control request
        # either takes effect in full or not at all.
        for index, code in points:
            if station.selects.get(index) != code:
                return Response(
                    function=OPERATE,
                    status=STATUS_NO_SELECT,
                    reason="no matching select",
                )
        for index, code in points:
            _apply(station, index, code)
            station.selects.pop(index, None)
        return Response(function=OPERATE, status=STATUS_OK, reason="operated")
    # A direct operate discards any pending select for the points it touches.
    for index, _code in points:
        station.selects.pop(index, None)
    for index, code in points:
        _apply(station, index, code)
    return Response(function=DIRECT_OPERATE, status=STATUS_OK, reason="direct operate")


def handle_frame(frame, station):
    """Push one link frame through the outstation and return a response."""
    if not isinstance(station, Outstation):
        raise ApplicationError("handle_frame needs an outstation")
    try:
        link = parse_link(frame)
    except LinkError as error:
        return Response(dropped=True, reason=str(error))
    try:
        segment = parse_transport(link.data)
        payload = _reassemble(segment, station)
    except TransportError as error:
        return Response(dropped=True, reason=str(error))
    if payload is None:
        return Response(pending=True, reason="fragment accepted")
    try:
        apdu = parse_apdu(payload)
    except ApplicationError as error:
        # A frame that passed the link and transport layers is still
        # delivered: a malformed control request is answered at the
        # application layer instead of being swallowed. Only CRC failures
        # and incomplete fragments are silent drops.
        if len(payload) >= 2 and payload[1] in (SELECT, OPERATE, DIRECT_OPERATE):
            return Response(
                function=payload[1],
                status=STATUS_BAD_CODE,
                reason=str(error),
            )
        return Response(dropped=True, reason=str(error))
    if apdu.function == READ:
        return _read(apdu, station)
    if apdu.function in (SELECT, OPERATE, DIRECT_OPERATE):
        return _control(apdu, station)
    return Response(
        function=apdu.function, status=STATUS_UNSUPPORTED, reason="unsupported function"
    )


def format_response(response):
    """Render a response as one stable line."""
    if not isinstance(response, Response):
        raise ApplicationError("format_response needs a response")
    if response.dropped:
        return "drop %s" % response.reason
    if response.pending:
        return "partial %s" % response.reason
    points = ",".join("%d:%d" % item for item in response.points)
    status = 0xFF if response.status is None else response.status
    return "fn=0x%02x status=0x%02x points=%s" % (response.function, status, points)
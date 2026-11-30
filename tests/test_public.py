"""Public contract tests for the DNP3 outstation."""

from __future__ import annotations

from dnp3out import (
    crc16,
    handle_frame,
    new_outstation,
    parse_apdu,
    parse_link,
    parse_transport,
    read_points,
)


def link(payload, control=0xC4, destination=1, source=2):
    data = payload
    header = (
        b"\x05\x64"
        + bytes([5 + len(data)])
        + bytes([control])
        + destination.to_bytes(2, "little")
        + source.to_bytes(2, "little")
    )
    frame = bytearray(header) + crc16(header).to_bytes(2, "little")
    for offset in range(0, len(data), 16):
        block = data[offset:offset + 16]
        frame += block + crc16(block).to_bytes(2, "little")
    return bytes(frame)


def fragment(payload, sequence=0, fir=True, fin=True):
    header = (0x80 if fir else 0) | (0x40 if fin else 0) | (sequence & 0x3F)
    return bytes([header]) + payload


def read_apdu(start, stop, qualifier=0x00):
    return bytes([0xC0, 0x01, 30, 1, qualifier, start, stop])


def control_apdu(function, indices, codes):
    header = bytes([0xC0, function, 12, 1, 0x17, len(indices)]) + bytes(indices)
    body = b"".join(bytes([code]) + b"\x00" * 10 for code in codes)
    return header + body


def test_link_and_application_layers_are_decoded() -> None:
    frame = link(fragment(read_apdu(0, 2)))
    parsed = parse_link(frame)
    assert (parsed.destination, parsed.source, parsed.control) == (1, 2, 0xC4)
    segment = parse_transport(parsed.data)
    assert (segment.fir, segment.fin, segment.sequence) == (True, True, 0)
    apdu = parse_apdu(segment.payload)
    assert apdu.function == 0x01
    assert read_points(apdu, {0: 5, 1: 7, 2: 9}) == (0, 1, 2)


def test_crc16_matches_the_known_check_value() -> None:
    assert crc16(b"123456789") == 0xEA82
    assert crc16(b"") == 0xFFFF


def test_fragments_are_reassembled_before_decoding() -> None:
    apdu = read_apdu(0, 2)
    station = new_outstation({0: 5, 1: 7, 2: 9})
    first = handle_frame(link(fragment(apdu[:3], sequence=0, fin=False)), station)
    second = handle_frame(link(fragment(apdu[3:], sequence=1, fir=False)), station)
    assert first.pending is True
    assert (second.function, second.status) == (0x01, 0x00)
    assert second.points == ((0, 5), (1, 7), (2, 9))


def test_select_is_consumed_by_operate() -> None:
    station = new_outstation({0: 0})
    selected = handle_frame(link(fragment(control_apdu(0x03, [0], [0x01]))), station)
    operated = handle_frame(link(fragment(control_apdu(0x04, [0], [0x01]))), station)
    again = handle_frame(link(fragment(control_apdu(0x04, [0], [0x01]))), station)
    assert selected.status == 0x00
    assert operated.status == 0x00
    assert again.status == 0x02


def test_direct_operate_clears_a_pending_select() -> None:
    station = new_outstation({0: 0})
    handle_frame(link(fragment(control_apdu(0x03, [0], [0x01]))), station)
    direct = handle_frame(link(fragment(control_apdu(0x05, [0], [0x02]))), station)
    late = handle_frame(link(fragment(control_apdu(0x04, [0], [0x01]))), station)
    assert direct.status == 0x00
    assert late.status == 0x02
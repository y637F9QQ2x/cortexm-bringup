"""Mutation fuzzing: malformed input only ever raises ParseError (or LimitError), outputs stay within their caps."""

from __future__ import annotations

import json
import os
import random
import re
import time

from cortexm_bringup.core import bringup, programming, report, svd
from cortexm_bringup.core.arch import irq_cap
from cortexm_bringup.core.bringup import BringupOptions, analyze, finish
from cortexm_bringup.core.errors import ParseError
from cortexm_bringup.core.model import APPLY, STATUSES, Image, Profile, Region, Segment, StoreEvent, VectorTable
from cortexm_bringup.core.report import markdown, metadata_summary, plaintext
from cortexm_bringup.core.svd import MAX_INTERRUPTS, parse_svd
from cortexm_bringup.core.vectors import MAX_TABLES, SYSTEM_WORDS, find_tables, table_at
from cortexm_bringup.core.veneers import find_sg

from fwgen import FLASH, SCS, SCS_NS, Firmware, standard_table, svd_xml, words

ITERATIONS = 2500
PROFILES = (None, Profile(6, False), Profile(7, True), Profile(8, False), Profile(8, True))
SPECIAL_BYTES = (0x00, 0x01, 0x7F, 0xE9, 0xFF, 0xF0)
INFLATED = (0xFFFFFFFF, 0x20010000, 0xE000ED08, 0x7FFFFFFF, 0x08000001, 0x0)
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")


def mutate(rng: random.Random, data: bytes) -> bytes:
    buf = bytearray(data)
    for _ in range(rng.randint(1, 6)):
        choice = rng.random()
        if not buf:
            buf += bytes([rng.randrange(256)])
        position = rng.randrange(len(buf))
        if choice < 0.3:
            buf[position] ^= 1 << rng.randrange(8)
        elif choice < 0.45:
            buf[position] = rng.choice(SPECIAL_BYTES + (rng.randrange(256),))
        elif choice < 0.55:
            del buf[position:position + rng.randint(1, 8)]
        elif choice < 0.65:
            buf[position:position] = words(rng.choice(INFLATED + (rng.randrange(1 << 32),)))
        elif choice < 0.9:  # an inflated word over an aligned table entry: the layout stays in place
            aligned = position & ~3
            buf[aligned:aligned + 4] = words(rng.choice(INFLATED + (rng.randrange(1 << 32),)))
        else:
            del buf[rng.randrange(len(buf)):]
    return bytes(buf)


def top_base(data: bytes) -> int:
    """The highest 4 KiB aligned base at which ``data`` still fits in the 32-bit space."""
    return max(0, ((1 << 32) - len(data)) & ~0xFFF)


def image_sources():
    sources = []
    fw = Firmware(FLASH, 0x1000)
    standard_table(fw, 0, irqs=12)
    sources.append(fw.bytes())
    fw = Firmware(FLASH, 0x2000)
    standard_table(fw, 0, irqs=2)
    standard_table(fw, 0x1000, irqs=4, lpc=True)
    sources.append(fw.bytes())
    fw = Firmware(0, 0x1000)
    standard_table(fw, 0x80, irqs=3, base=FLASH, secure_fault=True)
    sources.append(fw.bytes())
    fw = Firmware(0x10000000, 0x1000)
    table = standard_table(fw, 0, irqs=2)
    fw.veneer(0xF00, table.targets[1])
    fw.veneer(0xF10, table.targets[2])
    sources.append(fw.bytes())
    minimal = Firmware(FLASH, 0x100)
    minimal.put(0, words(0x20001000, FLASH + 9))
    sources.append(minimal.bytes())
    return sources


def check_tables(search, profile):
    assert len(search.tables) <= MAX_TABLES + 1
    assert sum(t.primary for t in search.tables) <= 1
    for table in search.tables:
        assert table.status in STATUSES and 0 <= table.irq_count <= irq_cap(profile)
        assert len(table.entries) <= 16 + table.irq_count and 0 <= table.score <= 100
        assert all(0 <= word <= 0xFFFFFFFF for word in table.entries)


def test_find_tables_on_mutated_images():
    rng = random.Random(2026)
    sources = image_sources()
    applied = 0
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(sources))
        base = rng.choice((0, FLASH, 0x10000000, 0x20000000, top_base(data)))
        profile = rng.choice(PROFILES)
        image = Image([Region(base, data)])
        search = find_tables(image, rng.choice((None, 0, 5, 496, 1000)), profile)
        check_tables(search, profile)
        applied += any(t.status == "APPLY" for t in search.tables)
    assert applied > ITERATIONS // 10  # only the bases the sources are linked at fit


def test_find_sg_on_mutated_veneer_images():
    rng = random.Random(7)
    fw = Firmware(0x10000000, 0x800)
    entry = fw.stub(0x100)
    for offset in range(0x700, 0x780, 8):
        fw.veneer(offset, entry)
    source = fw.bytes()
    found = 0
    for _ in range(ITERATIONS):
        data = mutate(rng, source)
        image = Image([Region(0x10000000, data)])
        result = find_sg(image)
        for veneer in result.veneers:
            assert veneer.address % 2 == 0 and veneer.kind in ("veneer", "inline")
            if veneer.kind == "veneer":
                assert image.in_file(veneer.target, 2) and veneer.target != veneer.address
                found += 1
    assert found > ITERATIONS


def mutate_text(rng: random.Random, data: bytes) -> bytes:
    """Change characters between tags only, so most documents stay well-formed and reach the value checks."""
    buf = bytearray(data)
    spans = [i for i in range(1, len(buf)) if buf[i - 1] not in b"<" and buf[i] not in b"<>/&"
             and data.rfind(b">", 0, i) > data.rfind(b"<", 0, i)]
    for _ in range(rng.randint(1, 4)):
        if spans:
            buf[rng.choice(spans)] = rng.choice(b"0123456789xX#+kKmM -_.:ABCZaz	")
    return bytes(buf)


def svd_sources():
    irqs = tuple((f"IRQ_{n}", n * 3, f"interrupt {n}") for n in range(20))
    plain_svd = svd_xml("CM33", irqs, num_interrupts=80)
    return [plain_svd, svd_xml(None, irqs[:3]), svd_xml("CM0PLUS", (("A", "0x1F", "x"), ("B", "#11", "y")))]


def test_parse_svd_on_mutated_documents():
    rng = random.Random(11)
    sources = svd_sources()
    hostile = [b"<!DOCTYPE device [<!ENTITY a \"aaaa\">]>", b"<a>" * 80, b"<value>" + b"9" * 40 + b"</value>",
               b"&a;", b"<interrupt><name>x</name><value>4k</value></interrupt>", b"\xff\xfe", b"<![CDATA[",
               b"<?xml version='1.0' encoding='bogus-enc'?>"]
    parsed = 0
    for _ in range(ITERATIONS):
        source = rng.choice(sources)
        data = mutate_text(rng, source) if rng.random() < 0.5 else mutate(rng, source)
        if rng.random() < 0.3:
            position = rng.randrange(len(data) + 1)
            data = data[:position] + rng.choice(hostile) + data[position:]
        try:
            info = parse_svd(data)
        except ParseError:
            continue
        parsed += 1
        assert len(info.interrupts) <= MAX_INTERRUPTS
        for value, name, description, peripheral in info.interrupts:
            assert 0 <= value <= 495 and NAME.match(name) and len(description) <= 200 and "\n" not in description
            assert peripheral == "" or NAME.match(peripheral)
        assert info.num_interrupts is None or 0 <= info.num_interrupts <= 496
    assert parsed > ITERATIONS // 4


def random_events(rng: random.Random):
    events = []
    function = rng.choice((0x08000400, 0x08000800))
    for index in range(rng.randint(0, 40)):
        if rng.random() < 0.2:
            function = rng.choice((0x08000400, 0x08000800, 0x08000C00))
        base = rng.choice((SCS, SCS, SCS_NS, 0x20000000))
        offset = rng.choice((0xD08, 0xD90, 0xD94, 0xD98, 0xD9C, 0xDA0, 0xDA4, 0xDA8, 0xDAC, 0xDB0, 0xDB4, 0xDB8,
                             0xDC0, 0xDC4, 0xDD0, 0xDD4, 0xDD8, 0xDDC, 0xDE0, 0x100, rng.randrange(0x1000)))
        value = rng.choice((None, 0, 1, 0xFFFFFFFF, 0x10, rng.randrange(1 << 32), rng.randrange(256)))
        events.append(StoreEvent(function, function + 2 * index, base + offset, rng.choice((1, 2, 4, 4, 4, 8)), value))
    return events


def test_programming_decode_on_random_event_lists():
    rng = random.Random(3)
    for _ in range(ITERATIONS):
        profile = rng.choice(PROFILES[1:])
        decoded = programming.decode(random_events(rng), profile)
        assert len([r for r in decoded.mpu if r.bank == "S"]) <= programming.MAX_REGIONS
        assert len(decoded.sau) <= programming.MAX_REGIONS
        for note in decoded.notes:
            assert note.line.startswith("[cortexm] ") and "\n" not in note.line
        for region in decoded.mpu:
            assert region.base is None or 0 <= region.base <= 0xFFFFFFFF
            assert region.limit is None or 0 <= region.limit <= 0xFFFFFFFF


def check_table(table: VectorTable, profile):
    assert table.status in STATUSES and 0 <= table.irq_count <= irq_cap(profile)
    assert len(table.entries) == min(len(table.entries), SYSTEM_WORDS) + table.irq_count
    assert 0 <= table.score <= 100 and all(0 <= word <= 0xFFFFFFFF for word in table.entries)


#: ``(index into image_sources(), where the image is opened, link address minus that, table offsets)``.
TABLE_SOURCES = ((0, FLASH, 0, (0,)), (1, FLASH, 0, (0, 0x1000)), (2, 0, FLASH, (0x80,)),
                 (3, 0x10000000, 0, (0,)))


def test_table_at_on_mutated_images():
    rng = random.Random(5)
    sources = image_sources()
    found = 0
    for _ in range(ITERATIONS):
        index, opened, link_delta, offsets = rng.choice(TABLE_SOURCES)
        data = mutate(rng, sources[index])
        base = opened if rng.random() < 0.8 else rng.choice((0, FLASH, 0x10000000, top_base(data)))
        image = Image([Region(base, data)])
        if rng.random() < 0.8:
            address = base + rng.choice(offsets)
        elif rng.random() < 0.8:
            address = rng.choice(range(base, base + max(len(data), 1), 128))
        else:
            address = rng.choice((base - 4, base + len(data) - 8, base + 2))
        profile = rng.choice(PROFILES)
        delta = link_delta if rng.random() < 0.7 else \
            rng.choice((0, 0x80, -0x80, FLASH, -FLASH, rng.randrange(-(1 << 20), 1 << 20) & ~0x7F))
        table, reason = table_at(image, address, rng.choice((None, 0, 3, 96, 496, 2000)), profile, delta,
                                 ("VTOR write",))
        if table is None:
            assert isinstance(reason, str) and reason
            continue
        found += 1
        assert reason == "" and table.address == address and table.evidence == ("VTOR write",)
        check_table(table, profile)
    assert found > ITERATIONS // 10


def svd_infos(rng: random.Random):
    infos = [None, parse_svd(svd_xml("CM4", (("USART1", 0, "u"), ("TIM2", 3, "t")), num_interrupts=12)),
             parse_svd(svd_xml("CM33", (("TIMER0", 1, "t"),))), parse_svd(svd_xml("CM0PLUS", (("A", 31, "a"),)))]
    for source in svd_sources():
        try:
            infos.append(parse_svd(mutate_text(rng, source)))
        except ParseError:
            pass
    return infos


def multi_region_image(rng: random.Random, sources):
    """One to three mutated regions, sometimes with extra segments (an SVD import, mapped SCS, RAM)."""
    regions = []
    cursor = rng.choice((0, FLASH, 0x10000000))
    for _ in range(rng.randint(1, 3)):
        data = mutate(rng, rng.choice(sources))
        if cursor + len(data) > 1 << 32:
            break
        regions.append(Region(cursor, data))
        cursor = (cursor + len(data) + rng.choice((0, 0x80, 0x1000, 0x10000)) + 0x7F) & ~0x7F
    segments = [Segment(r.start, r.end) for r in regions]
    if rng.random() < 0.4:
        segments += rng.sample([Segment(0xE000E010, 0xE000E020, False, False),
                                Segment(0xE000E000, 0xE000F000, False, False),
                                Segment(0xE000E100, 0xE000E200, False, False),
                                Segment(0x20000000, 0x20004000, False, False)], rng.randint(1, 2))
    return Image(regions, segments if rng.random() < 0.6 else ())


def vtor_events(rng: random.Random, plan, image):
    """Random register writes plus VTOR writes at table positions that are really in the image."""
    events = random_events(rng)
    candidates = [t.address for t in plan.tables] + [r.start + 128 * rng.randrange(max(1, len(r.data) // 128))
                                                     for r in image.regions for _ in range(3)]
    for index, address in enumerate(candidates[:12]):
        events.append(StoreEvent(0x08000400, 0x08000400 + 2 * index, SCS + 0xD08, 4,
                                 (address | rng.choice((0, 0, 0x40))) & 0xFFFFFFFF))
    return events


def test_end_to_end_on_mutated_images():
    rng = random.Random(99)
    sources = image_sources()
    infos = svd_infos(rng)
    for iteration in range(ITERATIONS):
        image = multi_region_image(rng, sources)
        setting = rng.choice(("auto", "armv6-m", "armv7-m", "armv8-m.base", "armv8-m.main"))
        info = rng.choice(infos)
        if iteration % 10 == 0:  # now and then an SVD mutated right here
            try:
                info = parse_svd(mutate_text(rng, rng.choice(svd_sources())))
            except ParseError:
                info = None
        options = BringupOptions(profile=setting, max_sram_size=rng.choice((0, 1 << 20)),
                                 map_core_peripherals=rng.random() < 0.8)
        plan = analyze(image, info, options)
        for label in plan.functions:
            assert NAME.match(label.name) and label.address % 2 == 0
        for table in plan.tables:
            check_table(table, None)
        refs = [(0x08000400, 0x08000410 + 2 * n, rng.choice((0x22000000, 0x23FFFFFF, 0x42000004, 0x43FFFFFC)))
                for n in range(rng.randint(0, 3))]
        decoded = finish(plan, image, vtor_events(rng, plan, image), refs)
        assert len(plan.warnings) <= bringup.MAX_WARNINGS + 1 and len(decoded.warnings) <= bringup.MAX_WARNINGS + 1
        assert len(plan.tables) + len(decoded.tables) <= MAX_TABLES + 1
        assert all(t.status == APPLY for t in decoded.tables) and len(decoded.layouts) == len(decoded.tables)
        for block in plan.blocks:  # a typed block is always mapped
            assert any(p.start <= block.base and block.end <= p.end for p in plan.pages) or \
                any(s.start <= block.base and block.end <= s.end for s in image.segments) or \
                image.segments_overlapping(block.base, block.end), block.symbol
        texts = (markdown(plan, decoded, "T"), plaintext(plan, decoded, "T"))
        for text in texts:
            assert isinstance(text, str) and len(text) < 1 << 20
            assert len(text.splitlines()) < 40 * report.MAX_ROWS
        json.dumps(metadata_summary(plan, decoded))


def test_svd_warnings_stay_bounded_under_mutation():
    rng = random.Random(13)
    flood = svd_xml("CM4", [(f"N{n}", rng.choice(("x", 999, "")), "") for n in range(3000)])
    for _ in range(50):
        try:
            info = parse_svd(mutate_text(rng, flood))
        except ParseError:
            continue
        assert len(info.warnings) <= svd.MAX_WARNINGS + 1


def test_scans_stay_linear_on_large_and_adversarial_images():
    rng = random.Random(1)
    noise = bytes(rng.randrange(256) for _ in range(1 << 16)) * 64  # 4 MiB of noise
    # CPU-time algorithmic-regression guard, not a benchmark: process_time() ignores other processes' load.
    started = time.process_time()
    find_tables(Image([Region(FLASH, noise)]))
    find_sg(Image([Region(FLASH, noise)]))
    block = [0x20001000] + [0x08000001] * 31
    for slot in (7, 8, 9, 10, 13):  # reserved entries hold 0, as they must away from the reset position
        block[slot] = 0
    table_like = words(*block) * 8192  # every 128-byte position passes the checks
    search = find_tables(Image([Region(FLASH, table_like)]))
    assert len(search.tables) <= MAX_TABLES and any("vector tables were found" in w for w in search.warnings)
    sg_flood = Image([Region(FLASH, b"\x7f\xe9" * (1 << 20))])
    assert find_sg(sg_flood).warnings
    elapsed = time.process_time() - started
    if os.environ.get("CORTEXM_BRINGUP_PERF"):
        assert elapsed < 30

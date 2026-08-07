#!/usr/bin/env python3
"""
Markdown-based Asset Matcher - Figures and Tables
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Asset:
    key: str
    kind: str  # "Fig" or "Table"
    number: int
    page: int
    group_index: int
    images: list[str] = field(default_factory=list)
    caption: str = ""
    table_body: str = ""
    contexts: list[str] = field(default_factory=list)
    context_anchor_pages: list[int] = field(default_factory=list)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def load_content_list(path: Path) -> dict:
    if not path.exists():
        return {"images": {}, "tables": []}

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    images_map = {}
    tables = []

    # content_list.json may be a list or dict
    items = data if isinstance(data, list) else data.get('items', [])

    for item in items:
        item_type = item.get('type', '')

        if item_type == 'image':
            img_path = item.get('img_path', '')
            if img_path:
                filename = Path(img_path).name
                images_map[filename] = {'page': item.get('page_idx', 0), 'path': img_path}

        elif item_type == 'table':
            caption_list = item.get('table_caption') or []
            caption = caption_list[0] if caption_list else ""

            tables.append({
                'number': extract_table_number(caption),
                'caption': normalize_text(caption),
                'table_body': item.get('table_body', ''),
                'page': item.get('page_idx', 0),
                'img_path': item.get('img_path', ''),
            })

    return {"images": images_map, "tables": tables}


def extract_table_number(text: str) -> int:
    match = re.search(r'Table\s*(\d+)', text, re.I)
    return int(match.group(1)) if match else 0


def parse_markdown_for_figures(md_path: Path) -> list[Asset]:
    content = md_path.read_text(encoding='utf-8')
    lines = content.split('\n')

    assets = []
    current_images = []

    for i, line in enumerate(lines):
        img_matches = re.findall(r'!\[?\]\((images/[^)]+\.(?:jpg|png))\)?', line)
        if img_matches:
            current_images.extend(img_matches)
            continue

        caption_match = re.search(r'\b(Fig\.?)\s*(\d+)\.\s*(.+)', line, re.I)
        if caption_match:
            num = int(caption_match.group(2))
            caption_text = f"Fig. {num}. {caption_match.group(3).strip()}"

            assets.append(Asset(
                key=f"Fig{num}", kind="Fig", number=num, page=0, group_index=0,
                images=current_images.copy(), caption=normalize_text(caption_text),
            ))
            current_images = []
            continue

        if re.match(r'^<table>', line):
            current_images = []

    return assets


def parse_markdown_for_tables(md_path: Path) -> dict[int, dict]:
    content = md_path.read_text(encoding='utf-8')
    lines = content.split('\n')

    tables_md = {}

    for i, line in enumerate(lines):
        match = re.match(r'^(Table)\s+(\d+)\s*\.\s*(.+)', line, re.I)
        if match:
            num = int(match.group(2))
            caption = match.group(3).strip()
            tables_md[num] = {'caption': f"Table {num}. {caption}", 'line_num': i}
            continue

        match2 = re.match(r'^(Table)\s+(\d+)\s*$', line, re.I)
        if match2:
            num = int(match2.group(2))
            next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if next_line and not next_line.startswith('<table>'):
                tables_md[num] = {'caption': f"Table {num}. {next_line}", 'line_num': i}
            else:
                tables_md[num] = {'caption': f"Table {num}.", 'line_num': i}

    return tables_md


def match_tables_from_content_list(assets: list[Asset], content_list: dict, md_path: Path) -> list[Asset]:
    tables_cl = content_list.get('tables', [])
    tables_md = parse_markdown_for_tables(md_path)

    for table_cl in tables_cl:
        num = table_cl['number']
        if num == 0:
            continue

        caption = table_cl['caption']

        # If content_list caption is too short or incomplete, get it from md
        use_md_caption = False
        if not caption or len(caption) < 10:
            use_md_caption = True
        elif not re.match(r'^Table\s*\d+\.?', caption, re.I):
            # Missing "Table X" prefix
            use_md_caption = True

        if use_md_caption and num in tables_md:
            caption = tables_md[num]['caption']
        elif use_md_caption:
            continue  # md also does not have it, drop it

        # Save the table's image path
        img_path = table_cl.get('img_path', '')

        assets.append(Asset(
            key=f"Table{num}", kind="Table", number=num,
            page=table_cl['page'], group_index=0,
            caption=normalize_text(caption),
            table_body=table_cl.get('table_body', ''),
            images=[img_path] if img_path else [],
        ))

    return assets


def match_tables_from_md(assets: list[Asset], md_path: Path) -> list[Asset]:
    tables_md = parse_markdown_for_tables(md_path)
    matched_nums = {a.number for a in assets if a.kind == "Table"}

    for num, table_info in tables_md.items():
        if num in matched_nums:
            continue
        if len(table_info['caption']) < 15:
            continue

        assets.append(Asset(
            key=f"Table{num}", kind="Table", number=num,
            page=0, group_index=0, caption=table_info['caption'],
        ))

    return assets


def assign_pages_and_groups(assets: list[Asset], content_list: dict) -> list[Asset]:
    images_map = content_list.get('images', {})

    merged = {}
    for asset in assets:
        if asset.key not in merged:
            merged[asset.key] = asset
        else:
            merged[asset.key].images.extend(asset.images)

    assets = list(merged.values())

    for asset in assets:
        if asset.images:
            filename = Path(asset.images[0]).name
            if filename in images_map:
                asset.page = images_map[filename]['page']

    assets.sort(key=lambda a: (a.page, 0 if a.kind == "Fig" else 1000, a.number))

    page_group_counts = {}
    for asset in assets:
        page = asset.page
        kind = asset.kind
        if page not in page_group_counts:
            page_group_counts[page] = {"Fig": 0, "Table": 0}
        asset.group_index = page_group_counts[page][kind]
        page_group_counts[page][kind] += 1

    return assets


def extract_contexts(assets: list[Asset], md_path: Path) -> list[Asset]:
    content = md_path.read_text(encoding='utf-8')

    for asset in assets:
        patterns = [rf'\b{asset.key}\b', rf'\b{asset.kind}\.?\\s*{asset.number}\b']
        contexts = []

        for pattern in patterns:
            for match in re.finditer(pattern, content, re.I):
                start = max(0, match.start() - 200)
                end = min(len(content), match.end() + 200)
                ctx = content[start:end]
                ctx = re.sub(r'!\[\?\]\([^)]+\)', '[IMAGE]', ctx)
                ctx = re.sub(r'<[^>]+>', '', ctx)
                ctx = normalize_text(ctx)

                if ctx not in contexts:
                    contexts.append(ctx)
                if len(contexts) >= 3:
                    break
            if len(contexts) >= 3:
                break

        asset.contexts = contexts

    return assets


def generate_filename(asset: Asset) -> str:
    return f"Page.{asset.page + 1:03d}-Group.{asset.group_index:02d}-Cap.{asset.key}"


def concat_images(image_paths, output_path, images_dir):
    try:
        from PIL import Image
    except ImportError:
        if image_paths:
            # Try to copy the first available image
            for base in [images_dir, images_dir.parent]:
                for p in image_paths:
                    candidate = base / p
                    if not candidate.exists() and '/' in p:
                        candidate = base / Path(p).name
                    if candidate.exists():
                        shutil.copy2(candidate, output_path)
                        return
        return

    images = []
    for p in image_paths:
        found = False
        for base in [images_dir, images_dir.parent]:
            candidate = base / p
            if not candidate.exists() and '/' in p:
                candidate = base / Path(p).name
            if candidate.exists():
                images.append(Image.open(candidate))
                found = True
                break
        if not found:
            print(f"Warning: Image not found: {p}")

    if not images:
        return

    if len(images) == 1:
        images[0].save(output_path)
        return

    total_width = sum(img.width for img in images)
    max_height = max(img.height for img in images)
    combined = Image.new('RGB', (total_width, max_height), (255, 255, 255))
    x = 0
    for img in images:
        combined.paste(img, (x, 0))
        x += img.width
    combined.save(output_path)


def write_asset(asset: Asset, output_dir: Path, images_dir: Path, concat_flag: bool):
    stem = generate_filename(asset)
    dest_json = output_dir / f"{stem}.json"
    dest_img = output_dir / f"{stem}.image.png"

    # Process image
    if asset.images:
        if concat_flag and len(asset.images) > 1:
            concat_images(asset.images, dest_img, images_dir)
        else:
            # Only copy the first image
            img_name = asset.images[0]
            src_img = None
            for base in [images_dir, images_dir.parent]:
                candidate = base / img_name
                if candidate.exists():
                    src_img = candidate
                    break
                if '/' in img_name:
                    name_only = Path(img_name).name
                    candidate2 = base / name_only
                    if candidate2.exists():
                        src_img = candidate2
                        break

            if src_img:
                shutil.copy2(src_img, dest_img)

    img_w, img_h = 0, 0
    try:
        from PIL import Image
        if dest_img.exists():
            with Image.open(dest_img) as img:
                img_w, img_h = img.size
    except Exception as e:
        # Silently ignore, keep size as 0
        pass

    data = {
        "group_size": [img_w, img_h],
        "image_size": [img_w, img_h],
        "image_concat_type": "multi" if len(asset.images) > 1 else "single_full",
        "captions": [asset.caption] if asset.caption else [],
        "caption_status": {
            "complete": bool(asset.caption and len(asset.caption) > 10),
            "incomplete": False,
            "rerecognized": False,
            "incomplete_reasons": {
                "missing_or_broken_start_label": False,
                "missing_sentence_terminator": False,
            }
        },
        "contexts": asset.contexts,
        "context_anchor_pages": asset.context_anchor_pages,
        "asset_key": asset.key,
        "asset_kind": asset.kind,
        "asset_number": asset.number,
        "page": asset.page,
        "group_index": asset.group_index,
    }

    if asset.table_body:
        data["table_body"] = asset.table_body

    with open(dest_json, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def process_paper(md_path: Path, output_dir: Path, content_list_path: Optional[Path], concat_flag: bool):
    print(f"Processing: {md_path.name}")

    content_list = load_content_list(content_list_path) if content_list_path and content_list_path.exists() else {"images": {}, "tables": []}

    assets = parse_markdown_for_figures(md_path)
    print(f"  Found {len(assets)} figures from markdown")

    assets = match_tables_from_content_list(assets, content_list, md_path)
    cl_tables = len([a for a in assets if a.kind == "Table"])
    print(f"  Matched {cl_tables} tables from content_list")

    assets = match_tables_from_md(assets, md_path)
    md_tables = len([a for a in assets if a.kind == "Table"])
    print(f"  Total tables: {md_tables}")

    assets = assign_pages_and_groups(assets, content_list)
    assets = extract_contexts(assets, md_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = md_path.parent / 'images'

    summary = {"figures": [], "tables": []}
    for asset in assets:
        write_asset(asset, output_dir, images_dir, concat_flag)

        entry = {"key": asset.key, "caption": asset.caption[:100] if asset.caption else "", "images": asset.images}

        if asset.kind == "Fig":
            summary["figures"].append(entry)
            print(f"  {asset.key}: {len(asset.images)} image(s)")
        else:
            summary["tables"].append(entry)
            print(f"  {asset.key}: table")

    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"  Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='Input: md file, or folder containing hybrid_auto subfolders')
    parser.add_argument('-o', '--output')
    parser.add_argument('-c', '--content-list')
    parser.add_argument('--no-concat', action='store_true')
    parser.add_argument('--batch-output', help='Batch output directory (e.g. output_batch_output)')
    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: {input_path} not found")
        return

    # If it's a folder, find all hybrid_auto subfolders
    if input_path.is_dir():
        paper_dirs = []

        # Mode 1: hybrid_auto/ subfolders directly under input_path
        for subdir in sorted(input_path.iterdir()):
            if subdir.is_dir():
                hybrid_auto = subdir / 'hybrid_auto'
                md_files = list(hybrid_auto.glob('*.md')) if hybrid_auto.exists() else []
                if md_files:
                    paper_dirs.append((subdir.name, md_files[0]))

        # Mode 2: input_path itself is hybrid_auto
        if not paper_dirs:
            md_files = list(input_path.glob('*.md'))
            if md_files:
                paper_id = input_path.parent.name
                paper_dirs.append((paper_id, md_files[0]))

        if not paper_dirs:
            print(f"No papers found in {input_path}")
            return

        print(f"Found {len(paper_dirs)} papers:")
        for pid, _ in paper_dirs:
            print(f"  - {pid}")
        print()

        for paper_id, md_file in paper_dirs:
            if args.batch_output:
                output_dir = Path(args.batch_output) / paper_id
            else:
                output_dir = md_file.parent / f"{md_file.stem}_figures"

            cl_path = md_file.parent / f"{md_file.stem}_content_list.json"
            if not cl_path.exists():
                cl_path = None

            print(f"Processing: {paper_id}")
            process_paper(md_file, output_dir, cl_path, not args.no_concat)
            print()

        print(f"Done! Processed {len(paper_dirs)} papers.")
        return

    # Single md file
    md_path = input_path
    if not md_path.suffix == '.md':
        print(f"Error: {md_path} is not a .md file")
        return

    # Determine output directory
    if args.batch_output:
        paper_id = md_path.parent.parent.name
        output_dir = Path(args.batch_output) / paper_id
    elif args.output:
        output_dir = Path(args.output)
    else:
        output_dir = md_path.parent / f"{md_path.stem}_figures"

    cl_path = None
    if args.content_list:
        cl_path = Path(args.content_list)
    else:
        potential = md_path.parent / f"{md_path.stem}_content_list.json"
        if potential.exists():
            cl_path = potential

    if cl_path:
        print(f"Using content_list: {cl_path.name}")

    process_paper(md_path, output_dir, cl_path, not args.no_concat)


if __name__ == '__main__':
    main()
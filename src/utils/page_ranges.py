def Parse_Page_Ranges(page_ranges: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    raw = str(page_ranges or "")
    raw = raw.replace("[", "").replace("]", "")
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            try:
                start_page = int(start_str.strip())
                end_page = int(end_str.strip())
            except ValueError:
                continue
        else:
            try:
                start_page = int(part)
                end_page = int(part)
            except ValueError:
                continue
        if start_page <= 0 or end_page <= 0:
            continue
        if end_page < start_page:
            start_page, end_page = end_page, start_page
        ranges.append((start_page, end_page))
    return ranges

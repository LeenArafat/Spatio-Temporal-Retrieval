import calendar
import dateparser
import re
import pandas as pd


def normalize_temporal_expressions(date_strings, ref_date):
    """Normalize temporal expressions while preserving precision and approximate modifiers."""
    if pd.isna(ref_date) or not date_strings:
        return []

    base_dt = ref_date.to_pydatetime() if hasattr(ref_date, "to_pydatetime") else ref_date
    results = []

    settings = {
        "RELATIVE_BASE": base_dt,
        "PREFER_DATES_FROM": "past", # a document published in June 2020 that mentions "January" probably refers to Jan 2020 not Jan 2021 (only if ambiguous)
        "STRICT_PARSING": False
    }

    for text in date_strings:
        # 1. Skip standalone numbers and generic periods
        if re.fullmatch(r"\d{1,3}", text) or re.fullmatch(
            r"(the\s+)?(week|month|year|day|days|weeks|months|years)",
            text,
            re.IGNORECASE
        ):
            continue

        # 2. Detect approximate modifiers (early / mid / late / end of)
        approx_match = re.match(r"^(early|mid|late|end\s+of)\s+", text, re.IGNORECASE)
        approx_type = approx_match.group(1).lower() if approx_match else None

        # 3. Remove descriptive prefixes for dateparser
        cleaned = re.sub(
            r"^(the\s+week\s+ended|week\s+ended|early|mid|late|end\s+of)\s+",
            "",
            text,
            flags=re.IGNORECASE
        ).strip()

        # 4. Parse expression (if invalid day like '32 Jan' or '30 Feb', drop the day and fall back to month precision)
        invalid_day_fallback = False
        parsed = dateparser.parse(cleaned, settings=settings)

        if not parsed:
            without_day = re.sub(r"(?<![/\d])\b([1-9]|[12]\d|3[0-9])(?:st|nd|rd|th)?\b(?![/\d])", "", cleaned).strip(" ,-") # catch the number that is probably an invalid day
            if without_day != cleaned:
                parsed = dateparser.parse(without_day, settings=settings)
                invalid_day_fallback = True

        if not parsed:
            continue

        # 5. Determine precision
        is_year_only = bool(re.fullmatch(r"\d{4}", cleaned)) or bool(
            re.fullmatch(r"(last|next|this)\s+year", cleaned, re.IGNORECASE)
        )
        has_month = bool(re.search(
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
            cleaned,
            re.IGNORECASE
        ))
        has_day = False if invalid_day_fallback else bool(re.search(
            r"(?<![/\d])\b([1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b(?![/\d])|\b(today|yesterday|tomorrow)\b",
            cleaned,
            re.IGNORECASE
        ))

        # 6. Format ISO value based on precision & approximation
        if is_year_only:
            iso_val = parsed.strftime("%Y") # case 1

        elif has_month and not has_day:
            if approx_type in {"early", "mid", "late", "end of"}:
                if approx_type == "early":
                    target_day = 5
                elif approx_type == "mid":
                    target_day = 15
                else:
                    last_day = calendar.monthrange(parsed.year, parsed.month)[1]
                    target_day = min(25, last_day)

                # Cap at publication day if in the same month and year as the article's <DATE>
                if parsed.year == base_dt.year and parsed.month == base_dt.month:
                    # suppose that a document was published in 4th/Jan and mentions "early Jan", the extracted day-value must not exceed the publish date
                    target_day = min(target_day, base_dt.day)

                iso_val = parsed.replace(day=target_day).strftime("%Y-%m-%d") # case 2 (a)
            else:
                iso_val = parsed.strftime("%Y-%m") # case 2 (b)
        else:
            iso_val = parsed.strftime("%Y-%m-%d") # case 3

        results.append({
            "text": text,
            "value": iso_val
        })

    return results
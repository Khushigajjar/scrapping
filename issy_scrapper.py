# -*- coding: utf-8 -*-


import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup

# ---- CONFIG ------------------------------------------------------------------

OUTPUT_DIR  = "issy_data"
BASE_URL    = "https://www.issy.com"
WAIT_TIME   = 15
PAGE_DELAY  = 2
MAX_RETRIES = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

chrome_options = Options()
# chrome_options.add_argument("--headless")
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--no-sandbox")
chrome_options.add_experimental_option("detach", True)

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=chrome_options,
)
wait = WebDriverWait(driver, WAIT_TIME)


# ---- SCRAPING HELPERS --------------------------------------------------------

def clean_text(html_source):
    """
    Extract all meaningful text from a page.
    Purely semantic - no class name dependency.
    Removes nav, footer, header, scripts, etc.
    """
    soup = BeautifulSoup(html_source, "html.parser")

    for tag in soup(["nav", "footer", "header", "script", "style",
                     "aside", "form", "noscript", "iframe", "button",
                     "meta", "link", "svg", "img"]):
        tag.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id="main-content")
        or soup.find(id="content")
        or soup.find("body")
    )

    text  = main.get_text(separator="\n", strip=True)
    lines = []
    seen  = set()
    for line in text.splitlines():
        line = line.strip()
        if line and line not in seen:
            seen.add(line)
            lines.append(line)
    return "\n".join(lines)


def scrape_url(url, retries=MAX_RETRIES):
    """Load a URL and return clean text. Retries on failure."""
    for attempt in range(1, retries + 1):
        try:
            driver.get(url)
            time.sleep(PAGE_DELAY)
            return clean_text(driver.page_source)
        except Exception as e:
            print(f"    [!] Attempt {attempt}/{retries} failed for {url}: {e}")
            time.sleep(3)
    print(f"    [X] Giving up on: {url}")
    return f"[FAILED TO SCRAPE: {url}]"


def get_internal_links(current_url):
    """
    From the CURRENTLY LOADED page, extract all internal issy.com links.
    Strips nav/footer to avoid picking up menu links.

    Returns list of {"url": ..., "text": ...}
    Only returns links that are CHILDREN of current_url
    (i.e. deeper in the URL path).
    """
    soup = BeautifulSoup(driver.page_source, "html.parser")

    # Remove navigation so we don't follow menu/header links
    for tag in soup(["nav", "footer", "header", "aside"]):
        tag.decompose()

    links      = []
    seen_hrefs = set()
    base_path  = current_url.rstrip("/")

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        text = a.get_text(strip=True)

        # Resolve relative URLs
        if href.startswith("/") and len(href) > 1:
            full_url = BASE_URL + href
        elif href.startswith(BASE_URL):
            full_url = href
        else:
            continue

        # Clean up trailing slash for comparison
        full_url = full_url.rstrip("/")

        # Skip already seen, anchors, utility pages
        if full_url in seen_hrefs:
            continue
        if any(s in full_url for s in ["#", "mailto:", "tel:", "/newsletter", "/search"]):
            continue
        # Must be a child URL (deeper path than current page)
        if not full_url.startswith(base_path + "/"):
            continue
        # Skip if it's the same page
        if full_url == base_path:
            continue

        seen_hrefs.add(full_url)
        links.append({"url": full_url, "text": text if text else full_url})

    return links


def get_all_links_on_page(current_url):
    """
    More aggressive version: gets ALL issy.com links on the page,
    not just children. Used for subcategory pages where article links
    may not follow a strict URL hierarchy (e.g. /villesjumelles vs /decouvrir-issy/...).
    Excludes the top-level category URLs to avoid going backwards.
    """
    soup = BeautifulSoup(driver.page_source, "html.parser")

    # Remove navigation
    for tag in soup(["nav", "footer", "header", "aside"]):
        tag.decompose()

    # Also remove breadcrumb (usually contains parent links we don't want)
    for tag in soup.find_all(class_=lambda c: c and "breadcrumb" in c.lower()):
        tag.decompose()

    links      = []
    seen_hrefs = set()

    # Top-level subcategory URLs to exclude (so we don't go backwards)
    exclude_patterns = [
        "/decouvrir-issy$",
        "/equipements-et-services$",
        "/vivre-a-issy$",
        "/vie-citoyenne$",
    ]

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        text = a.get_text(strip=True)

        if href.startswith("/") and len(href) > 1:
            full_url = BASE_URL + href
        elif href.startswith(BASE_URL):
            full_url = href
        else:
            continue

        full_url = full_url.rstrip("/")

        if full_url in seen_hrefs:
            continue
        if any(s in full_url for s in ["#", "mailto:", "tel:", "/newsletter",
                                        "/search", "?", "javascript"]):
            continue
        if full_url == current_url.rstrip("/"):
            continue
        if full_url == BASE_URL:
            continue

        seen_hrefs.add(full_url)
        links.append({"url": full_url, "text": text if text else full_url})

    return links


# ---- NAVIGATION --------------------------------------------------------------

def get_navigation_structure():
    """
    Open issy.com, click MA VILLE, extract the 4 categories
    and their subcategory links.

    Returns:
    {
      "Decouvrir Issy": [
        {"name": "International", "url": "https://www.issy.com/villesjumelles"},
        ...
      ],
      ...
    }
    """
    print("[*] Loading issy.com...")
    driver.get(BASE_URL)
    time.sleep(PAGE_DELAY)

    # Open the dropdown - Strategy 1: by ID
    try:
        btn = wait.until(EC.element_to_be_clickable((By.ID, "menu-ma-ville-btn")))
        btn.click()
        time.sleep(1)
        print("[+] Opened MA VILLE via button ID")
    except Exception:
        # Strategy 2: by visible text
        try:
            btn = wait.until(EC.element_to_be_clickable((
                By.XPATH,
                "//*[contains(translate(text(),'abcdefghijklmnopqrstuvwxyz',"
                "'ABCDEFGHIJKLMNOPQRSTUVWXYZ'),'MA VILLE')]"
            )))
            btn.click()
            time.sleep(1)
            print("[+] Opened MA VILLE via text match")
        except Exception as e:
            print(f"[!] Could not open dropdown: {e}")

    structure = {}

    # Strategy 1: .niveau-1 / .niveau-2 CSS
    try:
        niveau1_items = driver.find_elements(By.CSS_SELECTOR, ".niveau-1")
        if niveau1_items:
            print(f"[+] Found {len(niveau1_items)} categories via .niveau-1")
            for item in niveau1_items:
                cat_name  = item.text.strip().split("\n")[0]
                sub_links = item.find_elements(By.CSS_SELECTOR, ".niveau-2 a")
                subs = []
                for sub in sub_links:
                    name = sub.text.strip()
                    url  = sub.get_attribute("href")
                    if name and url and "issy.com" in url:
                        subs.append({"name": name, "url": url.rstrip("/")})
                if cat_name and subs:
                    structure[cat_name] = subs
                    print(f"    -> {cat_name}: {len(subs)} subcategories")
    except Exception as e:
        print(f"[!] .niveau CSS failed: {e}")

    # Strategy 2: XPath partial class match
    if not structure:
        print("[*] Trying XPath fallback...")
        try:
            items = driver.find_elements(
                By.XPATH,
                "//*[contains(@class,'niveau-1') or contains(@class,'menu-item')]"
            )
            for item in items:
                cat_name  = item.text.strip().split("\n")[0]
                sub_links = item.find_elements(By.XPATH, ".//a")
                subs = []
                for sub in sub_links:
                    name = sub.text.strip()
                    url  = sub.get_attribute("href") or ""
                    if name and BASE_URL in url:
                        subs.append({"name": name, "url": url.rstrip("/")})
                if cat_name and subs:
                    structure[cat_name] = subs
            if structure:
                print(f"[+] XPath fallback found {len(structure)} categories")
        except Exception as e:
            print(f"[!] XPath fallback failed: {e}")

    # Strategy 3: BeautifulSoup full harvest
    if not structure:
        print("[*] BeautifulSoup fallback...")
        soup = BeautifulSoup(driver.page_source, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            h, t = a["href"], a.get_text(strip=True)
            if h.startswith("/") and len(h) > 1 and t:
                links.append({"name": t, "url": BASE_URL + h})
            elif h.startswith(BASE_URL) and t:
                links.append({"name": t, "url": h})
        if links:
            structure["All Pages (Fallback)"] = links
            print(f"[+] Harvested {len(links)} links")

    return structure


# ---- CORE SCRAPER: 3 LEVELS --------------------------------------------------

def scrape_category(cat_name, subcategories, output_file):
    """
    Scrapes a full category, going 3 levels deep:

    Level 2: Each subcategory page     (e.g. /villesjumelles)
    Level 3: Each card/link on it      (e.g. /villesjumelles/weiden)

    Writes everything to output_file.
    """
    print(f"\n{'='*60}")
    print(f"CATEGORY : {cat_name}")
    print(f"OUTPUT   : {output_file}")
    print(f"{'='*60}")

    # Track all URLs we've already scraped to avoid duplicates
    scraped_urls = set()

    with open(output_file, "w", encoding="utf-8") as f:

        f.write(f"CATEGORY: {cat_name}\n")
        f.write("=" * 60 + "\n\n")

        for sub in subcategories:
            sub_name = sub["name"]
            sub_url  = sub["url"]

            # Skip if already scraped
            if sub_url in scraped_urls:
                continue
            scraped_urls.add(sub_url)

            print(f"\n  [LEVEL 2] Subcategory: {sub_name}")
            print(f"            URL: {sub_url}")

            # Write section header
            f.write(f"\n{'-'*50}\n")
            f.write(f"SUBCATEGORY: {sub_name}\n")
            f.write(f"URL: {sub_url}\n")
            f.write(f"{'-'*50}\n\n")

            # --- Scrape the subcategory page (Level 2) ---
            sub_text = scrape_url(sub_url)
            f.write(sub_text + "\n\n")

            # --- Find all article/card links on this page (Level 3) ---
            # Use the aggressive version since issy.com uses varied URL structures
            level3_links = get_all_links_on_page(sub_url)

            # Filter out links that are clearly other subcategories
            # (we only want articles/cards, not navigation links)
            level3_links = [
                lnk for lnk in level3_links
                if lnk["url"] not in scraped_urls
                and lnk["url"] != BASE_URL
                and not any(
                    lnk["url"] == s["url"]
                    for s in subcategories
                    if s["url"] != sub_url
                )
            ]

            print(f"            Found {len(level3_links)} article links (Level 3)")

            # --- Scrape each article/card (Level 3) ---
            for i, article in enumerate(level3_links, 1):
                art_url  = article["url"]
                art_text_label = article["text"]

                if art_url in scraped_urls:
                    print(f"              [{i}/{len(level3_links)}] SKIP (already scraped): {art_url}")
                    continue
                scraped_urls.add(art_url)

                print(f"              [{i}/{len(level3_links)}] {art_text_label[:55]}")

                # Write article header
                f.write(f"\n  >> ARTICLE: {art_text_label}\n")
                f.write(f"     URL: {art_url}\n\n")

                # Scrape the article page
                art_content = scrape_url(art_url)
                f.write(art_content + "\n\n")

                # --- Optional Level 4: some article pages also have sub-links ---
                # Only go deeper if the article URL is a child of the subcategory
                if sub_url in art_url:
                    level4_links = get_internal_links(art_url)
                    level4_links = [
                        lnk for lnk in level4_links
                        if lnk["url"] not in scraped_urls
                    ]
                    if level4_links:
                        print(f"                Found {len(level4_links)} deeper links (Level 4)")
                    for j, deep in enumerate(level4_links, 1):
                        deep_url   = deep["url"]
                        deep_label = deep["text"]
                        if deep_url in scraped_urls:
                            continue
                        scraped_urls.add(deep_url)
                        print(f"                  [{j}/{len(level4_links)}] {deep_label[:50]}")
                        f.write(f"\n    >>>> DEEP ARTICLE: {deep_label}\n")
                        f.write(f"         URL: {deep_url}\n\n")
                        deep_content = scrape_url(deep_url)
                        f.write(deep_content + "\n\n")

    file_size = os.path.getsize(output_file)
    print(f"\n  [DONE] {output_file} ({file_size:,} bytes, {len(scraped_urls)} pages scraped)")


# ---- MAIN --------------------------------------------------------------------

def main():
    print("\n[START] Issy.com 3-Level Scraper\n")

    category_file_map = {
        "decouvrir issy":          "decouvrir_issy.txt",
        "discover issy":           "decouvrir_issy.txt",
        "equipements et services": "equipements_services.txt",
        "facilities and services": "equipements_services.txt",
        "vivre":                   "vivre_issy.txt",
        "living":                  "vivre_issy.txt",
        "vie citoyenne":           "vie_citoyenne.txt",
        "civic":                   "vie_citoyenne.txt",
    }

    nav = get_navigation_structure()
    if not nav:
        print("[ERROR] Could not extract navigation. Exiting.")
        driver.quit()
        return

    print(f"\n[INFO] Found {len(nav)} categories\n")

    for cat_name, subcategories in nav.items():
        # Match to filename
        filename  = None
        cat_lower = cat_name.lower()
        for key, fname in category_file_map.items():
            if key in cat_lower or cat_lower in key:
                filename = fname
                break
        if not filename:
            safe     = "".join(c if c.isalnum() else "_" for c in cat_lower).strip("_")
            filename = f"{safe}.txt"

        output_path = os.path.join(OUTPUT_DIR, filename)
        scrape_category(cat_name, subcategories, output_path)

    driver.quit()

    print(f"\n{'='*60}")
    print(f"[COMPLETE] All files saved to: {OUTPUT_DIR}/")
    print(f"{'='*60}")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, fname))
        print(f"  {fname:<45}  {size:>10,} bytes")


if __name__ == "__main__":
    main()

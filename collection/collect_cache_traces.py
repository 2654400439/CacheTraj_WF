#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psutil
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.webdriver import Options


DEFAULT_INTERVALS = "5,30,60,300,1800,3600,21600,86400,432000,864000"


@dataclass(frozen=True)
class Site:
    index: int
    source_rank: int
    domain: str
    url: str


def log(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}")
    sys.stdout.flush()


def normalize_url(value: str) -> str:
    value = value.strip()
    return value if value.startswith(("http://", "https://")) else f"https://{value}"


def safe_filename(url: str, suffix: str) -> str:
    try:
        domain = url.split("/")[2]
    except IndexError:
        domain = url.replace("://", "_").replace("/", "_")
    domain_safe = re.sub(r"[^a-zA-Z0-9_-]", "_", domain)
    return f"{domain_safe}_{suffix}"


def interval_label(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600 and seconds % 60 == 0:
        return f"{seconds // 60}m"
    if seconds < 86400 and seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    return f"{seconds}s"


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def load_sites(csv_path: Path, max_sites: int | None = None) -> list[Site]:
    sites: list[Site] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row_num, row in enumerate(reader, 1):
            url = normalize_url(row.get("url") or row.get("domain") or "")
            if not url or url == "https://":
                continue
            domain = (row.get("domain") or url.split("/")[2]).strip().lower()
            selected_index = int(row.get("selected_index") or row_num)
            source_rank = int(row.get("source_rank") or row.get("rank") or selected_index)
            sites.append(Site(selected_index, source_rank, domain, url))
            if max_sites is not None and len(sites) >= max_sites:
                break
    return sites


def shard_sites(sites: list[Site], shard_index: int, num_shards: int) -> list[Site]:
    if num_shards <= 1:
        return sites
    return [site for pos, site in enumerate(sites) if pos % num_shards == shard_index]


def cleanup_processes() -> None:
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if proc.info["name"] in {"chrome", "chrome_crashpad_handler"}:
                proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def make_chrome_options(args: argparse.Namespace, profile_path: Path | None, cache_enabled: bool) -> Options:
    options = Options()
    if args.chrome_binary:
        options.binary_location = str(args.chrome_binary)
    options.set_capability("goog:loggingPrefs", {"performance": "ALL"})
    if profile_path is not None:
        options.add_argument(f"--user-data-dir={profile_path}")
    if args.headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-default-browser-check")
    options.add_argument("--no-first-run")
    options.add_argument("--disable-component-update")
    if not cache_enabled:
        options.add_argument("--disable-cache")
        options.add_argument("--disable-application-cache")
        options.add_argument("--disk-cache-size=0")
    if args.ignore_certificate_errors:
        options.add_argument("--ignore-certificate-errors")
    if args.user_agent:
        options.add_argument(f"user-agent={args.user_agent}")
    return options


def visit_site(args: argparse.Namespace, url: str, chrome_options: Options, output_dir: Path, safe_name: str) -> int:
    service = Service(str(args.chromedriver))
    driver = webdriver.Chrome(options=chrome_options, service=service)
    success = True
    browser_log = []
    try:
        driver.set_page_load_timeout(args.page_load_timeout)
        driver.get(url)
        time.sleep(args.page_stabilize_wait)
        browser_log = driver.get_log("performance")
    except TimeoutException as exc:
        log(f"    [timeout] {exc}")
        success = False
        try:
            driver.execute_script("window.stop();")
        except Exception:
            pass
    except Exception as exc:
        log(f"    [error] {exc}")
        success = False
    finally:
        try:
            if success and args.screenshot:
                driver.get_screenshot_as_file(str(output_dir / "screenshot" / f"{safe_name}.png"))
            driver.quit()
        except Exception as exc:
            log(f"    [cleanup warning] webdriver cleanup failed: {exc}")

    if success:
        with (output_dir / "browser_log" / f"{safe_name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for entry in browser_log:
                writer.writerow(entry.values())
    return 0 if success else -1


def capture_and_visit(args: argparse.Namespace, url: str, options: Options, output_dir: Path, safe_name: str) -> int:
    ensure_dirs(output_dir / "browser_log", output_dir / "screenshot", output_dir / "pcap")
    pcap_file = output_dir / "pcap" / f"{safe_name}.pcap"
    tcpdump_cmd = [
        "tcpdump",
        "-q",
        "-i",
        args.interface,
        args.tcpdump_filter,
        "-w",
        str(pcap_file),
    ]
    proc = None
    if not args.no_tcpdump:
        try:
            proc = subprocess.Popen(tcpdump_cmd, preexec_fn=os.setsid)
            time.sleep(args.tcpdump_warmup)
        except Exception as exc:
            log(f"    [warning] tcpdump failed to start: {exc}")
    result = visit_site(args, url, options, output_dir, safe_name)
    if proc is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    cleanup_processes()
    return result


def append_manifest(base_dir: Path, row: dict[str, object]) -> None:
    path = base_dir / "manifest.csv"
    exists = path.exists()
    fieldnames = [
        "timestamp",
        "group",
        "mode",
        "site_index",
        "source_rank",
        "domain",
        "url",
        "sample_label",
        "success",
        "pcap_path",
    ]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def record_sample(base_dir: Path, group: str, mode: str, site: Site, label: str, success: bool, output_dir: Path, safe_name: str) -> None:
    append_manifest(
        base_dir,
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "group": group,
            "mode": mode,
            "site_index": site.index,
            "source_rank": site.source_rank,
            "domain": site.domain,
            "url": site.url,
            "sample_label": label,
            "success": int(success),
            "pcap_path": str(output_dir / "pcap" / f"{safe_name}.pcap"),
        },
    )


def sample_done(output_dir: Path, safe_name: str) -> bool:
    return (output_dir / "pcap" / f"{safe_name}.pcap").exists()


def collect_no_cache(args: argparse.Namespace, group: str, sites: list[Site]) -> None:
    output_dir = args.output_dir / group / "no_cache"
    ensure_dirs(output_dir / "browser_log", output_dir / "screenshot", output_dir / "pcap")
    for round_idx in range(1, args.no_cache_rounds + 1):
        for site in sites:
            label = f"r{round_idx:02d}"
            safe_name = safe_filename(site.url, label)
            if sample_done(output_dir, safe_name):
                continue
            options = make_chrome_options(args, profile_path=None, cache_enabled=False)
            result = capture_and_visit(args, site.url, options, output_dir, safe_name)
            record_sample(args.output_dir, group, "no_cache", site, label, result == 0, output_dir, safe_name)


def collect_cache_ctsc(args: argparse.Namespace, group: str, sites: list[Site], intervals: list[int]) -> None:
    output_dir = args.output_dir / group / "cache"
    profile_root = args.output_dir / group / "_profiles"
    ensure_dirs(output_dir / "browser_log", output_dir / "screenshot", output_dir / "pcap", profile_root)
    for site in sites:
        golden_profile = profile_root / f"golden_{safe_filename(site.url, 'profile')}"
        if golden_profile.exists():
            shutil.rmtree(golden_profile, ignore_errors=True)

        safe_name_0 = safe_filename(site.url, "T_0s")
        result = capture_and_visit(
            args,
            site.url,
            make_chrome_options(args, golden_profile, cache_enabled=True),
            output_dir,
            safe_name_0,
        )
        record_sample(args.output_dir, group, "cache", site, "T_0s", result == 0, output_dir, safe_name_0)
        if result != 0 or not golden_profile.exists():
            shutil.rmtree(golden_profile, ignore_errors=True)
            continue

        for seconds in intervals:
            label = f"T_{interval_label(seconds)}"
            safe_name = safe_filename(site.url, label)
            run_profile = profile_root / f"run_{safe_filename(site.url, interval_label(seconds))}"
            if run_profile.exists():
                shutil.rmtree(run_profile, ignore_errors=True)
            shutil.copytree(golden_profile, run_profile)

            old_ld_preload = os.environ.get("LD_PRELOAD")
            old_faketime = os.environ.get("FAKETIME")
            os.environ["LD_PRELOAD"] = str(args.faketime_lib)
            os.environ["FAKETIME"] = f"+{seconds}s"
            try:
                result = capture_and_visit(
                    args,
                    site.url,
                    make_chrome_options(args, run_profile, cache_enabled=True),
                    output_dir,
                    safe_name,
                )
            finally:
                if old_ld_preload is None:
                    os.environ.pop("LD_PRELOAD", None)
                else:
                    os.environ["LD_PRELOAD"] = old_ld_preload
                if old_faketime is None:
                    os.environ.pop("FAKETIME", None)
                else:
                    os.environ["FAKETIME"] = old_faketime
                shutil.rmtree(run_profile, ignore_errors=True)
            record_sample(args.output_dir, group, "cache", site, label, result == 0, output_dir, safe_name)
        shutil.rmtree(golden_profile, ignore_errors=True)
    shutil.rmtree(profile_root, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect no-cache and CTSC cache-time website traces.")
    parser.add_argument("--sites-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", default="monitored")
    parser.add_argument("--max-sites", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--no-cache-rounds", type=int, default=2)
    parser.add_argument("--intervals", default=DEFAULT_INTERVALS, help="Comma-separated non-zero CTSC intervals in seconds.")
    parser.add_argument("--skip-no-cache", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--chrome-binary", type=Path, default=None)
    parser.add_argument("--chromedriver", type=Path, required=True)
    parser.add_argument("--faketime-lib", type=Path, required=True)
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--tcpdump-filter", default="tcp port 80 or tcp port 443 or udp port 443")
    parser.add_argument("--no-tcpdump", action="store_true")
    parser.add_argument("--tcpdump-warmup", type=float, default=1.0)
    parser.add_argument("--page-load-timeout", type=int, default=25)
    parser.add_argument("--page-stabilize-wait", type=float, default=3.0)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--screenshot", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ignore-certificate-errors", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--user-agent", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise SystemExit("--shard-index must be in [0, num_shards)")
    if args.skip_no_cache and args.skip_cache:
        raise SystemExit("Nothing to collect: both --skip-no-cache and --skip-cache are set.")

    sites = shard_sites(load_sites(args.sites_csv, max_sites=args.max_sites), args.shard_index, args.num_shards)
    intervals = [int(x) for x in args.intervals.split(",") if x.strip()]
    log(f"Loaded {len(sites)} sites for group={args.group}; intervals={intervals}")
    ensure_dirs(args.output_dir)
    shutil.copy2(args.sites_csv, args.output_dir / "sites.csv")

    if not args.skip_no_cache:
        collect_no_cache(args, args.group, sites)
    if not args.skip_cache:
        collect_cache_ctsc(args, args.group, sites, intervals)
    log("Collection finished.")


if __name__ == "__main__":
    main()


# Copyright 2026 Stephen Meisenbacher
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from pathlib import Path
from dstpr.profiles import DomainProfile, JOB_POSTING_PROFILE

DEFAULT_STORAGE_DIR = Path.home() / ".config" / "dstpr" / "profiles"

def save_defaults_if_missing(storage_dir: Path):
    storage_dir.mkdir(parents=True, exist_ok=True)

    for profile in [JOB_POSTING_PROFILE]:
        file_path = storage_dir / f"{profile.name}.json"
        if not file_path.exists():
            profile.save_to_json(storage_dir)

def run_profile_wizard():
    """Interactive CLI walking users through building a DomainProfile step-by-step."""
    print("=========================================")
    print("   DomainProfile Customization Wizard    ")
    print("=========================================\n")

    while True:
        name = input(
            "1. Enter a unique, short name for this profile (e.g., 'clinical_trials'): "
        ).strip()
        if name and name.replace("_", "").isalnum():
            break
        print("[ERROR] Invalid name. Use letters, numbers, and underscores only (no spaces).\n")

    print("\n2. Global Stop Phrases (Optional)")
    print("   Phrases that indicate junk text you want stripped out immediately.")
    print("   Leave blank and press Enter when finished.")
    stop_phrases = set()
    while True:
        phrase = input("   -> Add stop phrase: ").strip()
        if not phrase:
            break
        stop_phrases.add(phrase.lower())

    print("\n3. Positive Semantic Anchors (Required)")
    print("   Enter example sentences or questions describing the content you WANT to keep.")
    print("   Leave blank and press Enter when finished.")
    positive_anchors = []
    while True:
        anchor = input("   -> Add positive anchor: ").strip()
        if not anchor:
            if not positive_anchors:
                print("   [ERROR] You must provide at least one positive anchor.")
                continue
            break
        positive_anchors.append(anchor)

    print("\n4. Negative Semantic Anchors (Recommended)")
    print("   Enter topics or boilerplate phrases you WANT to reject.")
    print("   Leave blank and press Enter when finished.")
    negative_anchors = []
    while True:
        anchor = input("   -> Add negative anchor: ").strip()
        if not anchor:
            break
        negative_anchors.append(anchor)

    print("\n5. Lexical Action Keywords (Optional)")
    print("   Pipe-separated trigger verbs (e.g., 'write|design|build|analyze').")
    keywords = input("   -> Keyword pipe string (press Enter to skip): ").strip()
    action_keywords_regex = rf"\b({keywords})\b" if keywords else None

    print("\n6. Syntax Start Pattern (Optional)")
    print(r"   Regex matching sentence openings (e.g., '^(?:you\s+will|duties\s+include)\s+').")
    syntax_prefix = input("   -> Prefix regex (press Enter to skip): ").strip()
    syntax_start_pattern = syntax_prefix if syntax_prefix else None

    print("\n7. Optional Regex Filters (press Enter to skip any)")
    raw_noise_regex = input("   -> Raw noise regex (stripped before splitting): ").strip() or None
    metadata_line_regex = input("   -> Metadata line regex (drops matching lines): ").strip() or None
    junk_line_regex = input("   -> Junk line regex (dropped in post-processing): ").strip() or None

    custom_profile = DomainProfile(
        name=name,
        global_stop_phrases=stop_phrases,
        positive_semantic_anchors=positive_anchors,
        negative_semantic_anchors=negative_anchors,
        action_keywords_regex=action_keywords_regex,
        syntax_start_pattern=syntax_start_pattern,
        raw_noise_regex=raw_noise_regex,
        metadata_line_regex=metadata_line_regex,
        junk_line_regex=junk_line_regex
    )

    try:
        save_defaults_if_missing(DEFAULT_STORAGE_DIR)
        saved_path = custom_profile.save_to_json(DEFAULT_STORAGE_DIR)
        print("\n=========================================")
        print("[OK] Profile validated and saved!")
        print(f"Saved to: {saved_path}")
        print("=========================================")
    except Exception as e:
        print(f"\n[ERROR] Profile validation failed: {e}", file=sys.stderr)
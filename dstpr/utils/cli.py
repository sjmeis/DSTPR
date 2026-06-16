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
    """Interactive CLI walking users through building a configuration step-by-step."""
    print("=========================================")
    print("   DomainProfile Customization Wizard    ")
    print("=========================================\n")
    
    while True:
        name = input("1. Enter a unique, short name for this profile (e.g., 'university curricula'): ").strip()
        if name.isalnum():
            break
        print("❌ Invalid name. Please use alphanumeric characters only with no spaces.\n")

    print("\n2. Global Stop Phrases (Optional)")
    print("   Enter phrases that indicate junk text you want instantly stripped out.")
    print("   Type a phrase and hit Enter. Leave blank and hit Enter when finished.")
    stop_phrases = set()
    while True:
        phrase = input("   -> Add stop phrase: ").strip()
        if not phrase:
            break
        stop_phrases.add(phrase.lower())

    print("\n3. Structural Section Boundaries")
    print("   Map the structural categories your text usually shifts between.")
    print("   Example: Category Name 'REQUIREMENTS' -> Core Concept 'candidate qualifications, skills required'")
    section_anchors = {}
    while True:
        sec_name = input("\n   -> Enter section category uppercase key (or blank to finish): ").strip().upper()
        if not sec_name:
            if not section_anchors:
                print("   ❌ You must provide at least one structural section.")
                continue
            break
        sec_desc = input(f"   -> Describe what text means contextually in '{sec_name}': ").strip()
        section_anchors[sec_name] = sec_desc

    print("\n4. Set Default Fallback Category")
    print(f"   Available options: {list(section_anchors.keys())}")
    while True:
        default_sec = input("   Which category should un-sectioned baseline text fall into?: ").strip().upper()
        if default_sec in section_anchors:
            break
        print("   ❌ Match error. Must match one of your configured entries above.")

    print("\n5. Select Target Sections for Extraction")
    print(f"   Available categories: {list(section_anchors.keys())}")
    print("   Enter the categories you want to extract text from, separated by commas.")
    print("   (e.g., 'CORE,REQUIREMENTS' or 'ELIGIBILITY')")
    while True:
        target_input = input("   -> Target sections: ").strip()
        targets = [t.strip().upper() for t in target_input.split(",") if t.strip()]
        
        # Validation check
        if all(t in section_anchors for t in targets) and targets:
            break
        print("   ❌ Match error. One or more entries do not match your configured categories.")

    print("\n6. Target Semantic Anchor")
    print("   Provide a prototype 'anchor string' representing exactly what target information feels like.")
    print("   (e.g., 'learned knowledge, developed skills, acquired expertise')")
    target_anchor = input("   -> Anchor text: ").strip()

    print("\n7. Syntactic/Grammar Shortcuts")
    print("   List specific structural trigger-words split by pipes (e.g., 'learns|develops|practices').")
    keywords = input("   -> Keyword pipe string: ").strip()
    
    print("\n   Prefix phrase patterns if applicable (e.g., '^(?:skills\\s+includes\\s+)?').")
    syntax_prefix = input("   -> Prefix Regex (Press Enter to default to match-all): ").strip()
    if not syntax_prefix:
        syntax_prefix = r"^.*"

    custom_profile = DomainProfile(
        name=name,
        global_stop_phrases=stop_phrases,
        anchors=section_anchors,
        default_section=default_sec,
        target_sections=targets,
        target_semantic_anchor=target_anchor,
        action_keywords_regex=rf"\b({keywords})\b",
        syntax_start_pattern=syntax_prefix
    )

    try:
        save_defaults_if_missing(DEFAULT_STORAGE_DIR)
        saved_path = custom_profile.save_to_json(DEFAULT_STORAGE_DIR)
        print("\n=========================================")
        print("Success! Your profile is validated and locked in.")
        print(f"Saved to: {saved_path}")
        print("=========================================")
    except Exception as e:
        print(f"\n❌ Profile structure failed verification: {e}", file=sys.stderr)
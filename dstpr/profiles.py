from dataclasses import dataclass, field, asdict
import json
from pathlib import Path

@dataclass
class DomainProfile:
    name: str
    global_stop_phrases: set[str] = field(default_factory=set)
    anchors: dict[str, str] = field(default_factory=dict)
    default_section: str = "CORE"
    target_sections: list[str] = field(default_factory=list)

    positive_semantic_anchors: list[str] = field(default_factory=list)
    negative_semantic_anchors: list[str] = field(default_factory=list)
    
    action_keywords_regex: str = r"\b(write|design|build|develop|manage|lead|implement)\b"
    syntax_start_pattern: str = r"^.*" 

    def validate(self):
        if not self.positive_semantic_anchors:
            raise ValueError("DomainProfile must define at least one positive_semantic_anchor.")
        if not self.name.isalnum():
            raise ValueError("Profile name must be alphanumeric (no spaces or special characters).")
        if not self.section_anchors:
            raise ValueError("DomainProfile must define at least one section anchor.")
        if self.default_section not in self.anchors:
            raise ValueError(f"Default section '{self.default_section}' must be one of the defined section anchors.")
        for section in self.target_sections:
            if section not in self.anchors:
                raise ValueError(f"Target section '{section}' must match a key in section_anchors.")
        
    def save_to_json(self, target_dir: Path | str) -> Path:
        self.validate()
        dir_path = Path(target_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        file_path = dir_path / f"{self.name}.json"
        
        data = asdict(self)
        data['global_stop_phrases'] = list(data['global_stop_phrases'])
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
            
        return file_path

    @classmethod
    def load_from_json(cls, file_path: Path | str) -> 'DomainProfile':
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        data['global_stop_phrases'] = set(data['global_stop_phrases'])
        return cls(**data)
        

JOB_POSTING_PROFILE = DomainProfile(
    name="job postings",
    global_stop_phrases={"apply online", "click here", "equal opportunity employer", "visa sponsorship"},
    anchors={
        'CORE': "core job duties, daily responsibilities, tasks, project assignments, what you will build and execute on the job",
        'REQUIREMENTS': "candidate qualifications, required experience, required skills, degrees, interview assessment process, hiring criteria",
        'BOILERPLATE': "company overview, history, mission statement, office locations, perks and benefits, scam alerts, recruitment partners, privacy policies"
    },
    default_section="CORE",
    target_sections=['CORE', 'REQUIREMENTS'],
    positive_semantic_anchors=[
        "execute daily responsibilities, build systems, write clean code, handle operations",
        "collaborate across teams, design infrastructure, implement technical solutions",
        "conduct research, train machine learning models, manage technical deployments"
    ],
    negative_semantic_anchors=[
        "company mission statement, public benefit corporation, corporate history", "location details",
        "application instructions, interview process, stipend and compensation details",
        "recruiting partner, diversity statement, scam warnings", "equal opportunity employer"
    ],
    action_keywords_regex=r"\b(write|design|build|develop|manage|lead|collaborate|implement|maintain)\b",
    syntax_start_pattern=r"^(?:you\s+will\s+|responsibilities\s+include\s+)?",
)

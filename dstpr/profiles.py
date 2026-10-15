from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import re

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

    raw_noise_regex: str | None = None
    metadata_line_regex: str | None = None
    junk_line_regex: str | None = None

    def __post_init__(self):
        self._raw_noise_re = re.compile(self.raw_noise_regex, re.IGNORECASE) if self.raw_noise_regex else None
        self._meta_line_re = re.compile(self.metadata_line_regex, re.IGNORECASE) if self.metadata_line_regex else None
        self._junk_line_re = re.compile(self.junk_line_regex, re.IGNORECASE) if self.junk_line_regex else None
        self._action_kw_re = re.compile(self.action_keywords_regex, re.IGNORECASE) if self.action_keywords_regex else None
        self._syntax_start_re = re.compile(self.syntax_start_pattern, re.IGNORECASE) if self.syntax_start_pattern else None
        if self.global_stop_phrases:
            pattern = "|".join(map(re.escape, self.global_stop_phrases))
            self._stop_phrases_re = re.compile(rf"(?:{pattern})", re.IGNORECASE)
        else:
            self._stop_phrases_re = None

    def validate(self):
        if not self.positive_semantic_anchors:
            raise ValueError("DomainProfile must define at least one positive_semantic_anchor.")
        if not self.name.replace(" ", "").replace("_", "").isalnum():
            raise ValueError("Profile name must be alphanumeric.")
        if not self.anchors:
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
    global_stop_phrases={
        "apply online", "click here", "equal opportunity employer", "visa sponsorship",
        "eeo statement", "all qualified applicants", "background check required",
        "work authorization", "please follow instructions", "job requisition id"
    },
    raw_noise_regex=r'(?:created\s+with\s+sketch|-[a-z0-9]+-icon|https?://\S+|www\.\S+|help\s+summary|help\s+duties)',
    metadata_line_regex=r'^(?:appointment|work\ schedule|job\ family|series|supervisory\ status|announcement\ number|control\ number|pay\ scale|relocation|travel\ required)[\:\s]',
    junk_line_regex=r'(?:created\ with\ sketch|appointment\ type|work\ schedule|announcement\ number|control\ number|job\ family|help\ this\ job)',
    anchors={
        'CORE': "core job duties, daily responsibilities, tasks, project assignments, what you will build, manage, and execute on the job",
        'REQUIREMENTS': "candidate qualifications, required experience, required skills, degrees, certifications, hiring criteria, proficiencies",
        'BOILERPLATE': "company overview, culture, history, mission statement, office locations, perks and benefits, legal disclaimers, application instructions"
    },
    default_section="CORE",
    target_sections=['CORE', 'REQUIREMENTS'],
    positive_semantic_anchors=[
        "What are the core daily duties, responsibilities, and operational tasks performed in this role?",
        "Responsible for designing, building, developing, and maintaining technical systems, software, or equipment.",
        "Performs data analysis, conducts research, prepares reports, formulates budgets, and monitors program metrics.",
        "Collaborates with cross-functional teams, advises stakeholders, and coordinates activities across departments.",
        "Ensures regulatory compliance, performs inspections or clinical care, manages inventory, and delivers services.",
        "Supervises staff, assigns work to subordinates, leads projects, and manages organizational resources."
    ],
    negative_semantic_anchors=[
        "company history, corporate mission statement, organizational culture, workplace values, company overview",
        "how to apply, online application portal, submission instructions, resume requirements, upload documents",
        "salary range, compensation package, health insurance benefits, 401k matching, paid time off, employee perks",
        "equal opportunity employer policy, affirmative action, drug testing policy, background check investigation, security clearance requirements",
        "office locations, commute details, nearby amenities, regional lifestyle description, travel requirements",
        "job announcement details, position control number, pay scale grade, hiring agency contact information"
    ],
    action_keywords_regex=r"\b(write|design|build|develop|manage|lead|collaborate|implement|maintain|analyze|coordinate|deliver|execute|prepare)\b",
    syntax_start_pattern=r"^(?:you\s+will\s+|responsibilities\s+include\s+|duties\s+include\s+|responsible\s+for\s+)?"
)

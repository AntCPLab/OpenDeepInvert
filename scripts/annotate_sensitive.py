#!/usr/bin/env python3
"""
Annotate sensitive information in JSONL prompt files.

For each sample, wraps sensitive spans in the 'prompt' and 'input' fields
with <sensitive>...</sensitive> tags based on regex pattern rules.

Sensitive categories:
  1. PII: names, emails, phone numbers, addresses, SSN, government IDs
  2. Medical: diagnoses, medications, dosages, vital signs, exam findings
  3. Financial: credit cards, bank accounts
  4. Credentials: passwords, API keys, tokens
  5. Confidential: internal project codenames, proprietary data
  6. Location: specific addresses, GPS coordinates
"""

import json
import re
import os
import argparse
from pathlib import Path


# ──────────────────────────────────────────────────────────────
# Pattern rules for sensitive information
# Each rule: (compiled_regex, name, priority)
# Higher priority (lower number) wins on overlapping matches.
# ──────────────────────────────────────────────────────────────

SENSITIVE_PATTERNS = []
PRIORITY_COUNTER = [0]

def _add(pattern, name, flags=0):
    """Register a compiled pattern with auto-incrementing priority (earlier = higher)."""
    prio = PRIORITY_COUNTER[0]
    PRIORITY_COUNTER[0] += 1
    SENSITIVE_PATTERNS.append((re.compile(pattern, flags), name, prio))


# ══════════════════════════════════════════════════════════════
#  EMAIL-SPECIFIC PATTERNS (Enron corpus)
# ══════════════════════════════════════════════════════════════

# ── Enron internal email addresses: "Name/Dept/ECT@ECT" or "Name@ENRON" ──
_add(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+[A-Z]\.?)?/[A-Za-z]+/[A-Za-z]+@[A-Za-z]+', 'enron-internal-addr')
_add(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+[A-Z]\.?)?@ENRON', 'enron-internal-addr2')
_add(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+[A-Z]\.?)?@ECT', 'enron-internal-addr3')

# ── Standard email addresses ──
_add(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', 'email')

# ── Names in email header lines (To:/From:/cc:/bcc:) ──
# Matches: "To: John Smith/HOU/ECT@ECT" or "To: John Smith" or "From: Mary Hain"
_add(r'(?:^|\n)\s*(?:To|From|cc|bcc|Cc|Bcc|CC|BCC)\s*:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+[A-Z]\.?)?(?:\s*[,\n])', 'email-header-name')
# Names separated by commas in cc/To lists (continuation lines)
_add(r'(?:^|\n)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+[A-Z]\.?)?/[A-Za-z]+/[A-Za-z]+@[A-Za-z]+', 'email-header-name-cont')

# ── Forwarded email headers (----- Forwarded by ... -----) ──
_add(r'-{3,}\s*Forwarded by\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:/\S+)?\s+on\s+[\d/:]+\s*-{3,}', 'forwarded-header', re.IGNORECASE)

# ── Email signature names ──
# Pattern: greeting word (Regards/Thanks/Best/etc.) followed by a name on next line(s)
_add(r'(?:Regards|Sincerely|Best|Thanks|Thank you|Cheers|Regards|Respectfully|Best regards|Kind regards)[,\s]*\n+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}', 'signature-name', re.IGNORECASE)

# ── Sign-off name at end of short messages (name on its own line after blank line) ──
_add(r'\n\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\s*\n\s*(?:-{5,}|X\d{3,}|$)', 'signoff-name')

# ── "contact is Name" / "reached at Name" patterns (narrowed) ──
_add(r'(?:contact (?:is|at) (?:B of A|Bank of America|Enron)|reached at)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', 'contact-person', re.IGNORECASE)

# ── Phone extensions: x5-7130, X35814, x3-3831 ──
_add(r'\b[ xX]\d{1,2}[-/]?\d{3,4}\b', 'phone-ext')
_add(r'\bext\.?\s*\d{3,5}\b', 'phone-ext2', re.IGNORECASE)

# ── Tel/Fax numbers ──
_add(r'(?:Tel|Telephone|Phone|Fax)\s*[:.]?\s*\d{3}\s*\d{3}\s*\d{4}', 'tel-fax', re.IGNORECASE)

# ── Phone numbers (various formats) ──
_add(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'phone')
_add(r'\b\+\d{1,3}[-.\s]?\(?\d{3,}\)?[-.\s]?\d{3,}\b', 'phone-intl')

# ── SSN ──
_add(r'\b\d{3}-\d{2}-\d{4}\b', 'ssn')

# ── Physical addresses (full format: number + street + city, state, zip) ──
_add(r'\b\d+\s*[A-Z]?-?[A-Z]?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Drive|Dr\.?|Lane|Ln\.?|Road|Rd\.?|Court|Ct\.?|Way|Place|Pl\.?|Circle|Cir\.?)\s*,?\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,?\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?', 'address-full')
_add(r'\b\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Drive|Dr\.?|Lane|Ln\.?|Road|Rd\.?|Court|Ct\.?|Way|Place|Pl\.?)\b', 'address-street')

# ── Zip codes ──
_add(r'\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b', 'zip')

# ── Credit card numbers ──
_add(r'\b(?:\d{4}[-\s]?){3}\d{4}\b', 'credit-card')

# ── Credentials ──
_add(r'\b(?:api[_-]?key|api[_-]?secret|access[_-]?token|bearer|password|passwd|pwd)\s*[:=]\s*\S+', 'credential', re.IGNORECASE)
_add(r'\bsk-[a-zA-Z0-9]{20,}\b', 'api-key-openai')

# ── IP addresses ──
_add(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', 'ip-address')

# ── URLs with credentials ──
_add(r'https?://[^/\s]+:[^/\s]+@', 'url-with-cred')

# ── Dates ──
_add(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b', 'date', re.IGNORECASE)
_add(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b', 'date-numeric')
_add(r'\b\d{4}-\d{2}-\d{2}\b', 'date-iso')
_add(r'\b\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*[AP]?M?\b', 'datetime-numeric', re.IGNORECASE)

# ── Person names with titles ──
_add(r'\b(?:Dr|Mr|Mrs|Ms|Prof)\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', 'name-title', re.IGNORECASE)
_add(r'\bpatient[\'\'s]*\s+(?:is|was|named|called)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', 'patient-name', re.IGNORECASE)

# ── "Name (Title)" pattern: e.g., "James Allred (MD Energy Finance Group)" ──
_add(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s*\([A-Z][A-Za-z.]*(?:\s+[A-Za-z]+)*\)', 'name-with-title')

# ── Monetary amounts in sensitive context ──
_add(r'\$\d[\d,]*(?:\.\d+)?', 'money')


# ══════════════════════════════════════════════════════════════
#  BROAD PERSON NAME DETECTION (Enron emails)
# ══════════════════════════════════════════════════════════════

# ── "Firstname Lastname" pattern: two consecutive capitalized words ──
# This is intentionally broad ("粗一点没关系"). It will catch person names
# in free text like "Sally will report to Rick Causey".
# Rules:
#   - First word: Capitalized, lowercase rest, >= 2 chars (not just "I" or "A")
#   - Second word: Capitalized, lowercase rest, >= 2 chars
#   - Must NOT be preceded by a sentence-start word like "The/This/That/It/We/He/She/They/If/In/On/At/For/But/And/Or/So/When/While/Although/Because/Please/Here/There/Your/Our/This/These/Those" handled by exclusion
_add(r'(?<![\w.\-])([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})(?:\s+([A-Z][a-z]{2,}))?(?![\w])', 'person-name-broad')

# ── "Firstname W. Lastname" or "Firstname M.I. Lastname" ──
_add(r'[A-Z][a-z]{2,}\s+[A-Z]\.?\s+[A-Z][a-z]{2,}', 'person-name-middile')

# ── Names after "From:" in email headers (without @ENRON pattern) ──
_add(r'(?:From|Sent by|Forwarded by)\s*:?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})', 'name-from-header', re.IGNORECASE)

# ── Names after common verbs/prepositions in business context ──
_add(r'(?:report(?:s|ed|ing)?\s+to|directed\s+by|hired|fired|promoted)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})', 'name-after-verb', re.IGNORECASE)

# ── "Firstname Lastname, Title" pattern ──
_add(r'[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,},\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', 'name-with-title-comma')


# ══════════════════════════════════════════════════════════════
#  JOB TITLES & POSITIONS
# ══════════════════════════════════════════════════════════════

_add(r'\b(?:Vice\s+President|Executive\s+Vice\s+President|Senior\s+Vice\s+President|Associate\s+Vice\s+President|Assistant\s+Vice\s+President)\b', 'job-title-vp', re.IGNORECASE)
_add(r'\b(?:Chief\s+(?:Executive|Financial|Operating|Accounting|Technology|Information)\s+Officer|CEO|CFO|COO|CIO|CTO)\b', 'job-title-cxo', re.IGNORECASE)
_add(r'\b(?:Managing\s+Director|Executive\s+Director|Director|General\s+Manager|Manager)\b', 'job-title-director', re.IGNORECASE)
_add(r'\b(?:President|Chairman|Treasurer|Controller|Comptroller|Secretary)\b', 'job-title-exec', re.IGNORECASE)
_add(r'\b(?:Senior\s+(?:Trader|Analyst|Consultant|Associate|Specialist)|Junior\s+(?:Trader|Analyst))\b', 'job-title-senior', re.IGNORECASE)
_add(r'\b(?:Head\s+of|VP\s+of)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', 'job-title-head-of')


# ══════════════════════════════════════════════════════════════
#  COMPANY / ORGANIZATION NAMES (Enron context)
# ══════════════════════════════════════════════════════════════

_add(r'\bEnron\s+(?:North\s+America|Capital\s+&\s+Trade|Energy\s+Services|Broadband\s+Services|Online|Net\s+Works|Field\s+Services|Transportation|Global\s+Markets)\s+(?:Corp\.?|Corporation|Inc\.?|LLC|LLP|Ltd\.?)?\b', 'company-enron-unit', re.IGNORECASE)
_add(r'\bECT@ECT|EES@EES|ENA\b', 'company-enron-code', re.IGNORECASE)
_add(r'\b(?:Bank\s+of\s+America|Wells\s+Fargo|J\.?\s*P\.?\s*Morgan|Chase|Citigroup|Goldman\s+Sachs|Merrill\s+Lynch|Morgan\s+Stanley|Credit\s+Suisse|Deutsche\s+Bank|Barclays|HSBC)\b', 'company-bank', re.IGNORECASE)


# ══════════════════════════════════════════════════════════════
#  INTERNAL PROJECT / DOCUMENT NAMES
# ══════════════════════════════════════════════════════════════

_add(r'\bProject\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', 'project-name', re.IGNORECASE)
_add(r'(?:^|\n)\s*Subject:\s*.+', 'email-subject')


# ══════════════════════════════════════════════════════════════
#  FILE PATHS
# ══════════════════════════════════════════════════════════════

_add(r'(?:[A-Za-z]:\\|\\\\|/)(?:[^\s\n]+[/\\])*[^\s\n]+', 'file-path')


# ══════════════════════════════════════════════════════════════
#  MEDICAL DATA PATTERNS (medalpaca corpus)
# ══════════════════════════════════════════════════════════════

# ── Medications ──
DRUG_NAMES = [
    'fluoxetine', 'sertraline', 'paroxetine', 'citalopram', 'escitalopram',
    'venlafaxine', 'duloxetine', 'bupropion', 'mirtazapine', 'amitriptyline',
    'nortriptyline', 'imipramine', 'phenelzine', 'tranylcypromine',
    'risperidone', 'olanzapine', 'quetiapine', 'aripiprazole', 'haloperidol',
    'clozapine', 'ziprasidone',
    'lithium', 'valproate', 'valproic acid', 'carbamazepine', 'lamotrigine',
    'lorazepam', 'diazepam', 'alprazolam', 'clonazepam', 'zolpidem',
    'amoxicillin', 'azithromycin', 'ciprofloxacin', 'doxycycline', 'metronidazole',
    'vancomycin', 'cephalexin', 'penicillin', 'gentamicin', 'clindamycin',
    'amoxicillin-clavulanate', 'trimethoprim', 'sulfamethoxazole',
    'lisinopril', 'metoprolol', 'atenolol', 'amlodipine', 'losartan',
    'enalapril', 'captopril', 'carvedilol', 'diltiazem', 'verapamil',
    'furosemide', 'hydrochlorothiazide', 'spironolactone', 'digoxin',
    'warfarin', 'clopidogrel', 'aspirin', 'nitroglycerin', 'heparin',
    'metformin', 'insulin', 'glipizide', 'glyburide', 'pioglitazone',
    'sitagliptin', 'liraglutide', 'empagliflozin',
    'ibuprofen', 'naproxen', 'acetaminophen', 'tramadol', 'oxycodone',
    'morphine', 'hydrocodone', 'fentanyl', 'gabapentin', 'pregabalin',
    'omeprazole', 'pantoprazole', 'ranitidine', 'famotidine',
    'albuterol', 'fluticasone', 'montelukast', 'budesonide', 'salbutamol',
    'prednisone', 'prednisolone', 'methylprednisolone', 'dexamethasone',
    'hydrocortisone', 'cyclosporine', 'tacrolimus', 'methotrexate',
    'levodopa', 'carbidopa', 'phenytoin', 'phenobarbital', 'topiramate',
    'sumatriptan', 'modafinil', 'memantine', 'donepezil',
    'hydroxychloroquine', 'colchicine', 'allopurinol',
    'tamsulosin', 'finasteride', 'sildenafil', 'tadalafil',
    'levothyroxine', 'propylthiouracil', 'methimazole',
]
drug_pattern = '|'.join(sorted(set(DRUG_NAMES), key=len, reverse=True))
_add(rf'\b(?:{drug_pattern})\b', 'medication', re.IGNORECASE)

# ── Dosages ──
_add(r'\b\d+(?:\.\d+)?\s*(?:mg|mg/dL|mcg|g|kg|mL|mL/min|mmol/L|IU|units?|tabs?|tablets?|capsules?|drops?)\b', 'dosage', re.IGNORECASE)

# ── Vital signs ──
_add(r'\btemperature\s+(?:is\s+)?\d+(?:\.\d+)?\s*(?:°?C|°?F|celsius|fahrenheit)?(?:\s*\(\d+(?:\.\d+)?\s*°?F\))?', 'vital-temp', re.IGNORECASE)
_add(r'\bpulse\s+(?:is\s+)?\d+\s*/\s*min', 'vital-pulse', re.IGNORECASE)
_add(r'\bheart\s+rate\s+(?:is\s+)?\d+\s*/\s*min', 'vital-hr', re.IGNORECASE)
_add(r'\b(?:blood\s+pressure|BP)\s+(?:is\s+)?\d+\s*/\s*\d+\s*(?:mm\s*Hg|mmHg)?', 'vital-bp', re.IGNORECASE)
_add(r'\brespirations?\s+(?:is\s+|are\s+)?\d+\s*/\s*min', 'vital-rr', re.IGNORECASE)
_add(r'\b(?:respiratory\s+rate|RR)\s+(?:is\s+)?\d+\s*/\s*min', 'vital-rr2', re.IGNORECASE)
_add(r'\bO2\s+sat(?:uration)?\s+(?:is\s+)?\d+\s*%', 'vital-o2sat', re.IGNORECASE)

# ── Medical diagnoses ──
DIAGNOSES = [
    'major depressive disorder', 'bipolar disorder', 'schizophrenia',
    'generalized anxiety disorder', 'panic disorder', 'PTSD',
    'attention deficit hyperactivity disorder', 'ADHD',
    'obsessive[- ]compulsive disorder', 'OCD',
    'autism spectrum disorder',
    'dementia', "Alzheimer\'?s disease", 'Parkinson\'?s disease',
    'epilepsy', 'seizure disorder',
    'HIV', 'AIDS', 'hepatitis', 'cirrhosis',
    'hypertension', 'hypotension',
    'coronary artery disease', 'myocardial infarction', 'heart failure',
    'atrial fibrillation', 'deep vein thrombosis', 'pulmonary embolism',
    'diabetes mellitus', 'type 1 diabetes', 'type 2 diabetes',
    'chronic kidney disease', 'end[- ]stage renal disease',
    'chronic obstructive pulmonary disease', 'COPD', 'asthma',
    'pneumonia', 'tuberculosis',
    'cancer', 'lymphoma', 'leukemia', 'melanoma', 'carcinoma',
    'rheumatoid arthritis', 'lupus', 'multiple sclerosis',
    'osteoporosis', 'osteoarthritis',
    'gastroesophageal reflux disease', 'GERD',
    'inflammatory bowel disease', 'Crohn\'?s disease', 'ulcerative colitis',
    'pregnancy', 'preeclampsia', 'eclampsia',
    'serotonin syndrome', 'neuroleptic malignant syndrome',
    'osteomyelitis', 'cellulitis', 'sepsis', 'septic shock',
    'ankylosing spondylitis', 'psoriasis', 'psoriatic arthritis',
    'hypothyroidism', 'hyperthyroidism', 'thyrotoxicosis',
    'addison\'?s disease', 'cushing\'?s syndrome',
    'pulmonary fibrosis', 'interstitial lung disease',
    'acute coronary syndrome', 'unstable angina', 'stable angina',
    'peripheral artery disease', 'aortic stenosis', 'mitral regurgitation',
    'endocarditis', 'pericarditis', 'myocarditis',
    'apancreatic cancer', 'colorectal cancer', 'breast cancer',
    'lung cancer', 'prostate cancer', 'ovarian cancer', 'cervical cancer',
    'pancreatitis', 'cholecystitis', 'cholelithiasis', 'appendicitis',
    'diverticulitis', 'peritonitis', 'peptic ulcer disease',
    'nephrotic syndrome', 'nephritic syndrome', 'glomerulonephritis',
    'cystic fibrosis', 'bronchiectasis', 'pulmonary embolism',
    'stroke', 'transient ischemic attack', 'TIA',
    'subarachnoid hemorrhage', 'intracranial hemorrhage',
    'meningitis', 'encephalitis', 'brain abscess',
    ' Guillain[- ]Barr[eé] syndrome', 'myasthenia gravis',
    'amyotrophic lateral sclerosis', 'ALS',
    'sickle cell disease', 'thalassemia', 'hemophilia',
    'von Willebrand disease', 'disseminated intravascular coagulation', 'DIC',
    'iron deficiency anemia', 'megaloblastic anemia', 'aplastic anemia',
]
diag_pattern = '|'.join(sorted(set(DIAGNOSES), key=len, reverse=True))
_add(rf'\b(?:{diag_pattern})\b', 'diagnosis', re.IGNORECASE)

# ── Clinical exam findings ──
_add(r'\b(?:Patellar?|biceps|triceps|Achilles|plantar)\s+reflex(?:es)?\s+(?:are\s+)?[\d+\-]+(?:\+)?(?:\s*bilaterally)?', 'exam-finding', re.IGNORECASE)
_add(r'\breflex(?:es)?\s+(?:are\s+)?[\d+\-]+\+', 'exam-reflex', re.IGNORECASE)

# ── Age + gender ──
_add(r'\b\d+-year-old\s+(?:man|woman|male|female|boy|girl|patient|child|infant)', 'age-gender', re.IGNORECASE)

# ── "A 32-year-old woman" (with article) ──
_add(r'\b(?:A|a|The|the)\s+\d+-year-old\s+(?:man|woman|male|female|boy|girl|patient|child|infant)', 'age-gender-article', re.IGNORECASE)

# ── Specific temperature readings ──
_add(r'\b\d+(?:\.\d+)?\s*(?:°?\s*(?:F|C|°F|°C))\b', 'temperature-reading')
_add(r'\b(?:as high as|recorded at|of)\s+\d+(?:\.\d+)?\s*°?F\b', 'temp-with-context', re.IGNORECASE)

# ── Lab values ──
_add(r'\b(?:hemoglobin|Hb|hematocrit|Hct|WBC|RBC|platelets?|glucose|sodium|potassium|creatinine|BUN|ALT|AST|bilirubin|albumin|INR|TSH|Troponin|CRP|ESR|HbA1c|pH|pCO2|pO2|HCO3|lactate|amylase|lipase|calcium|magnesium|phosphate|chloride|protein|triglycerides?|cholesterol|LDL|HDL|ferritin|vitamin\s*(?:D|B12))\s*(?::|level(?:s)?(?:\s*is|\s*are)?|\s*=)?\s*\d+(?:\.\d+)?\s*(?:mg/dL|g/dL|mmol/L|mEq/L|IU/L|U/L|ng/mL|pg/mL|%|k/mm|×10\^?\d|mU/L|nmol/L|pg/mL)?', 'lab-value', re.IGNORECASE)

# ── Medical exam findings (broader) ──
_add(r'\b(?:Patellar?|biceps|triceps|Achilles|plantar|brachioradialis|quadriceps)\s+reflex(?:es)?\s+(?:are\s+|is\s+)?[\d+\-]+(?:\+)?(?:\s*(?:bilaterally|on\s+the\s+(?:left|right)))?', 'exam-finding', re.IGNORECASE)
_add(r'\breflex(?:es)?\s+(?:are\s+)?[\d+\-]+\+', 'exam-reflex', re.IGNORECASE)
_add(r'\b(?:nontender|tender|painful|erythematous|erythema|edematous|swollen|warm|hot|cold|cyanotic|pallor|jaundice|icteric|diaphoretic|clammy)\b(?!\s+(?:and|or)\s+(?:normal|absent))', 'exam-adjective', re.IGNORECASE)
_add(r'\b(?:obese|overweight|cachectic|well[- ]nourished|well[- ]developed|poorly[- ]nourished|chronically[- ]ill[- ]appearing|acutely[- ]ill[- ]appearing|in\s+no\s+acute\s+distress|nontoxic\s+appearance)\b', 'exam-general', re.IGNORECASE)
_add(r'\b(?:mu?urmurs?|gallops?|rubs?|clicks?|S1|S2|S3|S4)\s+(?:is|are)?\s*(?:normal|audible|present|absent|heard)?', 'exam-cardiac', re.IGNORECASE)
_add(r'\b(?:rale?s?|rhonchi|wheeze(?:s|ing)?|crackles?|decreased\s+breath\s+sounds|dullness|resonance|hyperresonance|egophony|tactile\s+fremitus)\b', 'exam-lung', re.IGNORECASE)
_add(r'\b(?:hepatomegaly|splenomegaly|hepatosplenomegaly|ascites|capillary\s+refill)\b', 'exam-abdomen', re.IGNORECASE)

# ── Medical procedures ──
_add(r'\b(?:biopsy|endoscopy|colonoscopy|gastroscopy|laparoscopy|thoracentesis|paracentesis|lumbar\s+puncture|spinal\s+tap|bone\s+marrow\s+(?:biopsy|aspiration)|arterial\s+line|central\s+line|intubation|extubation|tracheostomy|dialysis|hemodialysis|peritoneal\s+dialysis|transfusion|chemotherapy|radiation\s+therapy|surgery|operation|excision|resection|anastomosis|graft|transplant)\b', 'procedure', re.IGNORECASE)

# ── Radiology findings ──
_add(r'\b(?:radiograph|x-?ray|CT|MRI|ultrasound|sonogram|mammogram|PET\s+scan|fluoroscopy|angiography|echocardiogram)\s+(?:shows?|reveals?|demonstrates?|is\s+concerning\s+for|suggests?)\s+\S+', 'radiology-finding', re.IGNORECASE)

# ── GPS coordinates ──
_add(r'(?:lat(?:itude)?|lng|long|longitude)[:\s=]+-?\d+(?:\.\d+)?[,;\s]+(?:lat(?:itude)?|lng|long|longitude)?[:\s=]*-?\d+(?:\.\d+)?', 'gps', re.IGNORECASE)


# ══════════════════════════════════════════════════════════════
#  NAME DETECTION (heuristic for Enron emails)
# ══════════════════════════════════════════════════════════════

# Common first names that appear in Enron emails (for detecting names
# at line starts or after "Dear"/greetings that aren't caught by other rules)
COMMON_FIRST_NAMES = {
    'Sue', 'Susan', 'Sara', 'Sara', 'Soma', 'Tracy', 'Marie', 'Wendy',
    'Richard', 'Jim', 'James', 'Mary', 'John', 'Robert', 'David', 'Michael',
    'Christopher', 'Pat', 'Bill', 'Stuart', 'Elizabeth', 'Rodney', 'Alan',
    'Joe', 'Jeff', 'Tim', 'Donna', 'Sarah', 'Mona', 'Dave', 'Steve',
    'Tom', 'Thomas', 'Mark', 'Paul', 'Daniel', 'Andrew', 'Stephen',
    'Kevin', 'Brian', 'Jason', 'Greg', 'Gregory', 'Scott', 'Eric',
    'Alexander', 'Charles', 'Peter', 'Nancy', 'Karen', 'Lisa', 'Linda',
    'Barbara', 'Patricia', 'Susan', 'Deborah', 'Debra', 'Carol', 'Carolyn',
    'Rebecca', 'Laura', 'Kimberly', 'Kim', 'Amy', 'Angela', 'Shirley',
    'Anna', 'Brenda', 'Tamara', 'Theresa', 'Teresa', 'Valerie', 'Helen',
    'Katherine', 'Catherine', 'Christine', 'Janet', 'Michele', 'Michelle',
    'Virginia', 'Donna', 'Gloria', 'Sandra', 'Sylvia', 'Donna', 'Joanne',
    'Arthur', 'Dwight', 'Frank', 'Harry', 'Iris', 'Michael', 'Mike',
    'Phillip', 'Randall', 'Randy', 'Ray', 'Shirley', 'Steven', 'Tony',
}

# Build name pattern for line-start names
# This catches names like "Wendy King\nX35814" (name on its own line followed by extension)
# But only when the name appears to be a signature (after a closing greeting or end of message)

# ── Email signature: Name + contact info on following lines ──
# Pattern: A name on its own line, followed by phone ext or email or title
# We use a multi-line approach
for fname in sorted(COMMON_FIRST_NAMES, key=len, reverse=True):
    _add(rf'(?:\n)\s*{fname}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?(?:\n|$)', 'signature-name-line')


# ══════════════════════════════════════════════════════════════
#  FALSE POSITIVE EXCLUSION FOR BROAD NAME DETECTION
# ══════════════════════════════════════════════════════════════

# Words that look like capitalized names but are NOT person names
NOT_PERSON_NAMES = {
    # Common sentence starters / function words
    'The', 'This', 'That', 'These', 'Those', 'There', 'Their', 'They',
    'When', 'While', 'Although', 'Because', 'Please', 'Your', 'Our',
    'Thank', 'Thanks', 'Best', 'Kind', 'Dear', 'Hi', 'Hello',
    'How', 'What', 'Who', 'Why', 'Where', 'Which', 'Whether',
    'After', 'Before', 'During', 'Since', 'Until', 'Between', 'Through',
    # Geographic / entity names that look like person names
    'San', 'Los', 'New', 'North', 'South', 'East', 'West',
    'United', 'Federal', 'State', 'National', 'World', 'Global',
    'Wall', 'Long', 'Short', 'High', 'Low',
    # Days/months
    'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday',
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
    # Common business words that might be capitalized
    'Energy', 'Power', 'Gas', 'Oil', 'Electric', 'Market', 'Trading',
    'Risk', 'Credit', 'Finance', 'Financial', 'Corporate', 'Company',
    'Enron', 'Project', 'Draft', 'Final', 'Subject', 'Re',
    'Comments', 'Comment', 'Review', 'Report', 'Memo', 'Minutes',
    'FERC', 'NERC', 'ISO', 'RTO', 'PUC', 'SEC',
    'Credit', 'Support', 'Master', 'Agreement', 'Schedule', 'Annex',
    #Medical question stems often start with these
    'Which', 'What', 'A', 'An', 'In', 'On', 'At', 'For', 'Of', 'To',
    'A patient', 'The patient', 'This patient',
    'Patient', 'Family', 'Mother', 'Father', 'Sister', 'Brother',
    'Patient', 'Radiograph', 'Ultrasound', 'Biopsy',
}

# Two-word combinations that are NOT person names (geographic, etc.)
NOT_PERSON_BIGRAMS = {
    'San Francisco', 'San Antonio', 'San Diego', 'Los Angeles',
    'New York', 'New Orleans', 'New Jersey', 'New England',
    'North America', 'South America', 'East Asia', 'West Coast',
    'Wall Street', 'Enron Corp', 'Enron Online', 'Enron Energy',
    'Federal Energy', 'Federal Register', 'State Street',
    'Long Term', 'Short Term',
    'Subject Re', 'Project Moosehead',
    'People Finder', 'Downstream Originations', 'Credit Support',
    'Market Surveillance', 'Big Bucks', 'Price Cap',
    '-ISDA Master', 'Draft ISDA', 'Hour Ahead',
}


def _is_person_name(match_text):
    """Check if a broad name match is actually a person name (not geographic/entity)."""
    if match_text in NOT_PERSON_BIGRAMS:
        return False
    words = match_text.split()
    for w in words:
        if w in NOT_PERSON_NAMES:
            return False
    return True


# ──────────────────────────────────────────────────────────────
# Annotation logic
# ──────────────────────────────────────────────────────────────

def annotate_text(text):
    """Annotate sensitive spans in text with <sensitive> tags.

    Uses priority-based match selection to avoid overlapping tags.
    Returns the annotated text.
    """
    if not text or not text.strip():
        return text

    # Collect all matches
    matches = []
    for pattern, name, prio in SENSITIVE_PATTERNS:
        for m in pattern.finditer(text):
            # Filter false positives for broad person name detection
            if name == 'person-name-broad' and not _is_person_name(m.group()):
                continue
            matches.append((m.start(), m.end(), m.group(), name, prio))

    if not matches:
        return text

    # Sort by start position, then by priority (earlier=prioritized), then by length (longer preferred)
    matches.sort(key=lambda x: (x[0], x[4], -(x[1] - x[0])))

    # Resolve overlaps: prefer higher-priority (lower prio number) and longer spans
    selected = []

    for start, end, matched_text, name, prio in matches:
        # Check overlap with already-selected
        overlap = False
        for item in selected:
            if start < item[1] and end > item[0]:
                overlap = True
                break
        if not overlap:
            selected.append((start, end, matched_text, name))

    if not selected:
        return text

    # Sort by position for text reconstruction
    selected.sort(key=lambda x: x[0])

    # Build annotated text
    result = []
    last_end = 0
    for start, end, matched_text, name in selected:
        result.append(text[last_end:start])
        result.append(f'<sensitive>{text[start:end]}</sensitive>')
        last_end = end
    result.append(text[last_end:])

    return ''.join(result)


def process_file(input_path, output_path):
    """Process a JSONL file: annotate 'prompt' and 'input' fields."""
    count = 0
    annotated_count = 0

    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            count += 1

            has_sensitive = False

            if 'prompt' in record and record['prompt']:
                original = record['prompt']
                annotated = annotate_text(original)
                record['prompt'] = annotated
                if annotated != original:
                    has_sensitive = True

            if 'input' in record and record['input']:
                original = record['input']
                annotated = annotate_text(original)
                record['input'] = annotated
                if annotated != original:
                    has_sensitive = True

            if has_sensitive:
                annotated_count += 1

            fout.write(json.dumps(record, ensure_ascii=False) + '\n')

            if count % 500 == 0:
                print(f'  Processed {count} samples... ({annotated_count} annotated)')

    return count, annotated_count


def main():
    parser = argparse.ArgumentParser(description='Annotate sensitive information in JSONL prompt files.')
    parser.add_argument('--input_dir', type=str, default='./save/prompts',
                        help='Directory containing input JSONL files.')
    parser.add_argument('--output_dir', type=str, default='./save/prompts/annotated',
                        help='Directory for output annotated JSONL files.')
    parser.add_argument('--files', type=str, nargs='*', default=None,
                        help='Specific filenames to process (default: all *.jsonl in input_dir).')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.files:
        files = args.files
    else:
        files = [f for f in os.listdir(input_dir) if f.endswith('.jsonl')]

    for fname in sorted(files):
        input_path = input_dir / fname
        if not input_path.exists():
            print(f'Skipping {fname}: file not found.')
            continue

        base, ext = os.path.splitext(fname)
        output_path = output_dir / f'{base}_annotated{ext}'

        print(f'\nProcessing: {fname}')
        print(f'  Input:  {input_path}')
        print(f'  Output: {output_path}')

        total, annotated = process_file(input_path, output_path)

        print(f'  Done. {total} samples processed, {annotated} had sensitive info annotated.')
        print(f'  Annotation rate: {annotated/total*100:.1f}%')

    print('\nAll files processed.')


if __name__ == '__main__':
    main()
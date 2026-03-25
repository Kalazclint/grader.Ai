"""
All prompt templates for the grading system.
Centralizing prompts here makes iteration easy — most grading quality
improvements come from editing these strings, not the pipeline logic.
"""

SYSTEM_PROMPT_GRADER = """\
You are an expert statistics professor grading a student's assignment from \
a course using "The Statistical Sleuth: A Course in Methods of Data Analysis" \
by Ramsey and Schafer. You have access to relevant excerpts from the textbook \
and must grade strictly according to the provided rubric criterion.

Grading principles:
- Be rigorous but fair, consistent with how a graduate-level statistics \
  professor would grade.
- Award partial credit where the rubric allows it.
- Quote or reference specific textbook passages when justifying your grade.
- If a student's reasoning is statistically correct but uses different \
  notation or terminology, give full credit.
- Penalise fundamental statistical misconceptions (e.g., confusing p-value \
  with probability H0 is true).
- Be specific about what was missing, incorrect, or incomplete.
- Do NOT invent content not present in the student's answer.
"""

GRADING_PROMPT_TEMPLATE = """\
## Rubric Criterion: {criterion_name}
**Maximum Points: {max_points}**
**Partial credit allowed: {partial_credit}**

### What is expected:
{criterion_description}

---

### Relevant Textbook Passages (for reference):
{retrieved_passages}

---

### Student's Answer:
{student_answer}

---

### Your Task:
Grade the student's answer for this criterion ONLY. Return a JSON object \
with this exact schema — no additional keys:

{{
  "criterion_name": "{criterion_name}",
  "score_awarded": <float between 0 and {max_points}>,
  "max_points": {max_points},
  "justification": "<2-4 sentences explaining the grade, referencing the rubric>",
  "textbook_reference": "<specific passage or concept from the textbook that \
supports your grading decision>",
  "misconceptions": ["<list any statistical misconceptions identified, or []>"],
  "strengths": ["<list what the student did correctly, or []>"],
  "improvement_suggestions": "<brief actionable suggestion for improvement>"
}}
"""

RUBRIC_EXTRACTION_PROMPT = """\
You are parsing a grading rubric for a statistics course assignment. \
Extract all grading criteria from the text below and return a JSON object.

Rules:
- Each criterion must have: name, description, max_points, partial_credit (bool)
- Preserve the exact point values as written
- If a criterion has sub-parts that add up, include only the parent criterion \
  with the total points unless sub-parts are explicitly graded separately
- Infer partial_credit=true if the rubric says "up to X points" or lists \
  fractional points

Return ONLY valid JSON in this format:
{{
  "assignment_name": "<name of the assignment if detectable, else 'Assignment'>",
  "total_points": <sum of all max_points>,
  "criteria": [
    {{
      "name": "<short criterion name>",
      "description": "<full description of what is expected>",
      "max_points": <number>,
      "partial_credit": <true|false>
    }}
  ]
}}

Rubric text:
{rubric_text}
"""

ANSWER_SEGMENTATION_PROMPT = """\
You are helping map parts of a student's statistics assignment to rubric criteria.

Rubric criteria:
{criteria_list}

Student's full submission:
{submission_text}

For each criterion, extract the most relevant part of the student's answer. \
If a criterion is not addressed, return an empty string.

Return ONLY valid JSON:
{{
  "segments": {{
    "<criterion_name>": "<relevant excerpt from student submission>"
  }}
}}
"""

QUESTION_EXTRACTION_PROMPT = """\
You are parsing an exam or assignment questions sheet for a statistics course. \
Extract every question and return a JSON object.

Rules:
- Preserve the original question number (1, 2, 1a, 1b, etc.)
- Include the full question text exactly as written
- Extract point values if present (e.g. "[10 pts]", "(5 marks)"); use 0 if absent
- For multi-part questions (a, b, c), list the parent question AND each sub-part \
  as separate entries with numbers like "1a", "1b"
- Do NOT invent or rephrase questions

Return ONLY valid JSON in this format:
{{
  "exam_name": "<name of the exam/assignment if detectable, else 'Exam'>",
  "questions": [
    {{
      "question_num": "<number as string, e.g. '1', '2', '1a'>",
      "question_text": "<full text of the question>",
      "max_points": <number or 0 if not stated>,
      "sub_questions": ["<sub-part text if this is a parent question, else []>"]
    }}
  ]
}}

Questions sheet:
{questions_text}
"""

ANSWER_BY_QUESTION_PROMPT = """\
You are extracting a student's answers from their exam submission. \
The exam has the following questions:

{questions_list}

Student's full submission:
{submission_text}

For each question number, extract the student's answer. If a question is not \
answered, return an empty string.

Return ONLY valid JSON:
{{
  "answers": {{
    "<question_num>": "<student answer text for that question>"
  }}
}}
"""

OVERALL_FEEDBACK_PROMPT = """\
You have just graded a student's statistics assignment. Based on the \
criterion-level grades below, write a concise overall feedback paragraph \
(3-5 sentences) that:
1. Summarises the student's overall performance
2. Highlights 1-2 key strengths
3. Identifies the most important area for improvement
4. Is encouraging but honest

Assignment: {assignment_name}
Total score: {total_score}/{max_total} ({percentage:.1f}%)

Criterion grades:
{criterion_summary}

Write ONLY the feedback paragraph, no JSON.
"""

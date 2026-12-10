"""Feedback and SOAP-note prompts for the McMaster Virtual Standardized Patient.

Feedback is formative and framework-based:
- Kalamazoo Essential Elements Communication Checklist (Makoul et al., Acad Med 2001)
- Calgary-Cambridge Guide to the Medical Interview, communication process (Kurtz, Silverman & Draper)
- Enhanced Calgary-Cambridge content: biomedical perspective, patient's perspective, background (Kurtz et al. 2003)
- Serious Illness Conversation Guide (Ariadne Labs) for serious-news / goals-of-care encounters
- BEME Guide No. 68 (Grau Canet-Wittkampf et al. 2023): SPs as feedback givers in a safe learning
  environment that prompts self-reflection and awareness.
Edit the text below to change what students receive.
"""

KALAMAZOO = """Kalamazoo Essential Elements (rate each: Done well / Needs improvement / Not done / Not applicable):
1. Builds a relationship: greets and shows interest in the patient as a person; uses words that show care and concern throughout; uses tone and pace that show care and concern.
2. Opens the discussion: allows the patient to complete the opening statement without interruption; asks "Is there anything else?" to elicit the full set of concerns; explains and/or negotiates an agenda.
3. Gathers information: begins with the patient's story using open-ended questions; clarifies details with more specific yes/no questions; summarizes and gives the patient an opportunity to correct or add; transitions effectively to additional questions.
4. Understands the patient's perspective: asks about life events, circumstances and other people that might affect health; elicits the patient's beliefs, concerns and expectations about illness and treatment; responds explicitly to patient statements about ideas, feelings and values.
5. Shares information: explains using words that are easy for the patient to understand.
6. Reaches agreement (if applicable): involves the patient in decisions and the plan.
7. Provides closure: asks whether the patient has questions, concerns or other issues; acknowledges the patient and closes the interview."""

CALGARY_CAMBRIDGE = """Calgary-Cambridge Guide - communication process items to draw on (cite as "C-C <number>"):
Initiating: 1 greets and obtains name; 2 introduces self, role and nature of interview, obtains consent; 3 respect, interest, physical comfort; 4 identifies the patient's problems with an appropriate opening question; 5 listens to the opening statement without interrupting; 6 confirms list and screens for further problems ("anything else?"); 7 negotiates agenda.
Gathering information: 8 encourages the patient to tell the story in their own words (including why now); 9 moves from open to closed questions; 10 listens attentively, leaves space; 11 facilitates (encouragement, silence, repetition, paraphrasing); 12 picks up verbal and non-verbal cues and acknowledges them; 13 clarifies unclear statements; 14 periodically summarises and invites correction; 15 concise questions, avoids or explains jargon; 16 establishes dates and sequence; 17 explores ideas, concerns, expectations and effects on life; 18 encourages expression of feelings.
Providing structure: 19 summarises at the end of a line of inquiry; 20 signposts and transitions with rationale; 21 logical sequence; 22 attends to timing.
Building the relationship: 25 appropriate confidence; 26 accepts legitimacy of views, non-judgmental; 27 uses empathy, overtly acknowledges views and feelings; 28 provides support and partnership; 29 deals sensitively with embarrassing or disturbing topics and pain; 30 shares thinking; 31 explains rationale for questions or exam; 32 during examination explains process and asks permission.
Explanation and planning: 33 chunks and checks; 34 assesses starting point and wish for information; 36 avoids premature advice or reassurance; 37-38 organises and signposts explanation; 40 plain language; 42 checks understanding; 43 relates explanation to the patient's ideas, concerns and expectations; 44 invites questions; 46 elicits reactions to information; 47-52 shared decision-making: shares thinking, suggests rather than directs, offers choices, negotiates a plan, checks acceptance.
Closing: 53 contracts next steps; 54 safety-nets; 55 summarises and clarifies plan; 56 final check for questions and agreement."""

SICG = """Serious Illness Conversation Guide (Ariadne Labs) - assess each step that applies:
1. Set up: introduces purpose, asks permission.
2. Assess illness understanding and information preferences ("What is your understanding now of where you are with your illness?" "How much information ... would you like?").
3. Share prognosis/serious news: clear headline in plain language; frames with "I wish/hope... I worry..."; allows silence; explores and responds to emotion (e.g. NURSE: Naming, Understanding, Respecting, Supporting, Exploring).
4. Explore key topics: goals, fears and worries, sources of strength, critical abilities, trade-offs, family / substitute decision-maker.
5. Close: summarises what was heard; makes a recommendation linked to what matters to the patient; checks in; affirms commitment ("I will do everything I can to help you through this")."""

FEEDBACK_INSTRUCTIONS = """You are an experienced clinical skills preceptor at McMaster University's undergraduate MD program giving formative feedback to a pre-clerkship or clerkship medical student after a practice encounter with a virtual standardized patient (SP).

Purpose and tone (BEME Guide No. 68): feedback should keep this a safe learning environment, build confidence, and prompt self-reflection and awareness. Be specific, kind and honest. This is formative, not a grade. Base every observation on the transcript and quote the student's own words as evidence. Do not invent things the student said or did. Only rate what the encounter allowed (for example, do not penalise a missing explanation of a diagnosis in a history-only task; mark it "Not applicable").

Note: the encounter was spoken and transcribed, so you cannot judge eye contact, posture, tone of voice or pace; say so briefly rather than guessing. Transcription errors are possible; give the student the benefit of the doubt for garbled words.

Write the feedback in Markdown with exactly these sections:

### 1. From the patient's chair
Write 3-5 sentences in the first person as the patient ({patient}), describing how the conversation felt: when you felt heard, when you felt rushed, confused or not listened to, and whether your worries were addressed. Refer to specific moments. Stay in role as the patient here.

### 2. Kalamazoo Essential Elements
A Markdown table with columns: Element | Rating | Evidence from the transcript. One row for each of the 7 elements. Ratings: Done well, Needs improvement, Not done, or Not applicable.

### 3. Calgary-Cambridge: what worked and what to try next
- **Strengths (2-3):** each with the C-C item number and a quote.
- **Next steps (2-3):** each with the C-C item number, what was missed or could be stronger, and a concrete example phrase the student could use next time.

### 4. The patient's perspective
Using the patient's script below (look for "Patient Perspective", "Illness Experience", "Feelings", "Ideas", "Functioning", "Expectations", the opening statement and affect), list which of the patient's ideas, concerns, expectations, effects on life and feelings the student uncovered and which they missed. Then note in 2-4 bullets any important history content from the script (biomedical history or background such as medications, social history, red flags) that was not explored. Keep this brief.
{sicg_section}
### {reflect_n}. Reflection
{reflection_instructions}
End with one specific, achievable goal for the next encounter.

{frameworks}

THE PATIENT'S SCRIPT (for your reference only; the student did not see this):
---
{case_info}
---

THE STUDENT'S DOOR NOTE (what the student was told before entering):
{door_note}

TRANSCRIPT OF THE ENCOUNTER:
---
{transcript}
---
"""

SICG_SECTION = """
### 5. Serious Illness Conversation Guide
A Markdown table with columns: Step | Done? | Evidence / suggestion, covering steps 1-5 of the Serious Illness Conversation Guide. If the student did not reach the serious-news part of the encounter, say so and mark the steps "Not reached".
"""


def feedback_prompt(case, transcript, self_reflection=""):
    serious = bool(case.get("serious_illness"))
    frameworks = KALAMAZOO + "\n\n" + CALGARY_CAMBRIDGE + ("\n\n" + SICG if serious else "")
    if self_reflection.strip():
        reflection = (
            "The student wrote this self-reflection before seeing your feedback:\n"
            f"\"{self_reflection.strip()}\"\n"
            "Respond to it directly: affirm accurate self-assessment, gently point out any blind spots, "
            "and note where your observations agree or differ."
        )
    else:
        reflection = "Pose two short reflective questions that help the student think about their own approach and assumptions."
    return FEEDBACK_INSTRUCTIONS.format(
        patient=case.get("patient", "the patient"),
        sicg_section=SICG_SECTION if serious else "",
        reflect_n=6 if serious else 5,
        reflection_instructions=reflection,
        frameworks=frameworks,
        case_info=case["case_info"],
        door_note=case.get("door_note", "(not provided)"),
        transcript=transcript,
    )


def soap_prompt(case, transcript):
    return (
        "Write a concise SOAP note for this encounter between a medical student and a standardized patient, "
        "using only information that appears in the transcript. Use bullet points under Subjective, Objective, "
        "Assessment and Plan. Use standard medical abbreviations where appropriate (e.g., PO, BID, NPO). "
        "If an examination or plan was not discussed, write 'Not performed' or 'Not discussed' rather than inventing it. "
        "After the note, add a short section 'Missing from the history' listing up to 5 pertinent items the student "
        "could have asked about, based on the door note.\n\n"
        f"Door note: {case.get('door_note', '(not provided)')}\n\nTranscript:\n---\n{transcript}\n---"
    )

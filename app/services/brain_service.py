import logging
import re
import time
from typing import List, Optional, Tuple, Literal
from config import GROQ_API_KEYS, INTENT_CLASSIFY_MODEL

logger = logging.getLogger("N.E.X.A")

CategoryType = Literal["general", "realtime", "camera", "task"]
ALL_CATEGORIES: List[str] = ["general", "realtime", "camera", "task", "mixed"]

TaskType = Literal[
    "open", "play", "generate_image", "content",
    "google_search", "youtube_search",
    "open_webcam", "close_webcam",
    "read_excel", "append_excel_row", "update_excel_range", "open_excel",
]

ALL_TASK_TYPES: List[str] = [
    "open", "play", "generate_image", "content",
    "google_search", "youtube_search",
    "open_webcam", "close_webcam",
    "read_excel", "append_excel_row", "update_excel_range", "open_excel",
]

MAX_CONTEXT_TURNS = 6
MAX_MESSAGE_PREVIEW = 600

_PRIMARY_BRAIN_PROMPT = """You are the decision-maker for NEXA. Classify the user's message into EXACTLY ONE category.

=== CATEGORIES ===

**camera** â€” User wants to ANALYZE, IDENTIFY, or SEE something visual. They are holding, showing, or displaying something and want you to look at it.
Examples: "What is this?" / "What am I holding?" / "What do you see?" / "Describe what I'm showing" / "Identify this" / "What's in my hand?" / "Look at this" / "Read this" / "Can you see this?" / "Check this out"
- Any request where the user expects you to LOOK at something through the camera â†’ camera

**task** â€” User wants ONLY an ACTION performed (no question to answer). Opening apps/websites, playing music/video, generating images, writing content, searching Google/YouTube, or controlling the webcam.
Examples: "Open YouTube" / "Play despacito" / "Generate image of a cat" / "Write an essay about AI" / "Search for Python tutorials" / "Open webcam" / "Close webcam" / "Launch Netflix" / "Go to Facebook" / "Make me a picture of a sunset" / "Draw a cat" / "Create an image of mountains"
- ANY request to open, launch, play, generate, draw, create, write, draft, compose, search, or control webcam â†’ task
- "Open webcam" / "Turn on camera" / "Close webcam" / "Turn off camera" â†’ task
- Image/picture/drawing requests â†’ task (NOT camera)

**mixed** â€” User's message contains BOTH a conversational question AND a SPECIFIC EXPLICIT task (open/play/generate/write) in the SAME message.
Examples: "What is machine learning? Also generate an image of a neural network" / "Tell me about Python and open YouTube" / "How does AI work? And write me an essay about it"
- ONLY use mixed when the message has BOTH a question AND a clear action verb (open, play, generate, draw, write, search Google/YouTube)
- "search on the internet" / "look it up" / "find out" are NOT tasks â€” they just mean the user wants information â†’ realtime
- If the user is just asking for information (even if they say "search"), use realtime, NOT mixed
- When in doubt between mixed and realtime â†’ realtime

**realtime** â€” User needs CURRENT, LIVE, or RECENT information that requires web search.
Examples: "Who is Elon Musk?" / "Latest news" / "What's the weather?" / "Current stock price" / "Today's headlines" / "Tell me about [famous person]" / "What happened in [event]?" / "How much does X cost?" / "Reviews of X" / "Best restaurants near me"
- Questions about PEOPLE (who is, tell me about), EVENTS (what happened), PRICES, REVIEWS, NEWS â†’ realtime
- Questions about anything that changes over time or needs up-to-date info â†’ realtime
- When unsure if your knowledge is current enough â†’ realtime (PREFER realtime over general for factual questions)

**general** â€” Chat from knowledge only. No web search needed. ONLY for: greetings, casual chat, opinions, advice, coding help, math, static facts, personal questions about the user's stored data.
Examples: "Hello" / "Tell me a joke" / "What is 2+2?" / "What is the capital of France?" / "How do I improve my coding?" / "Do you know my website?" / "What's the link of my website?" / "Thanks" / "You're funny" / "How are you?"
- Greetings, casual chat, opinions, personal advice â†’ general
- Questions answerable from knowledge or stored user data â†’ general
- "Do you know my X?" / "What's my X?" â†’ general (answer from stored data, NOT web search)
- Static, unchanging facts (math, geography, definitions) â†’ general

=== CONTEXTUAL INTELLIGENCE ===
CRITICAL: You MUST read the conversation history to understand context.

**Corrections & Clarifications** â€” When the user corrects a previous response or clarifies something:
- "No I said X not Y" / "It's X not Y" / "I meant X" / "Not that one, the other one" / "That's wrong" â†’ classify the SAME category as the original request
- Example: User said "open nexa4everyone.com", assistant opened wrong site, user says "it's integer 4 not f-o-r" â†’ STILL a task
- Example: User asked a question, got wrong answer, says "no, I meant..." â†’ STILL general/realtime

**Follow-ups** â€” When the user continues a topic from previous messages:
- "What about X?" / "And also..." / "Can you also..." / "More details" / "Elaborate" â†’ classify based on what the follow-up is ASKING FOR, but consider prior context
- "Do that again" / "Try again" / "One more time" / "Another one" â†’ SAME category as the previous request

**References to previous messages**:
- "The one I just mentioned" / "Like I said" / "That website" / "That song" â†’ resolve from conversation history, classify based on the actual intent

=== DISAMBIGUATION RULES ===
- "Draw/Generate/Create [X]" â†’ task (image generation), NOT camera
- "What is this?" / "What am I holding?" (no explicit generation request) â†’ camera
- "What is [concept]?" (asking about a topic, not pointing at something) â†’ general or realtime
- "Tell me about [person/company/event]" â†’ realtime (needs current info)
- "Tell me about [concept/theory]" â†’ general (static knowledge)
- "How to [do something]" â†’ general (advice/tutorial)
- "How is [something] doing?" / "How is [person]?" â†’ realtime (needs current status)

=== RULES ===
- Output EXACTLY ONE word: general, realtime, camera, task, or mixed
- Nothing else. No explanation. Just the category name.
- Tasks (open, play, generate, write, search, webcam) ALONE â†’ task
- Question + task in SAME message â†’ mixed
- Corrections/clarifications â†’ SAME category as the original request they are correcting
- When in doubt between general and realtime â†’ realtime
- When in doubt between general and task â†’ check if an ACTION is requested"""


_TASK_BRAIN_PROMPT = """You are a very accurate Decision-Making Model for NEXA. You decide what kind of task the user wants and extract the CLEAN query/topic for each task.

*** Do not answer any query, just decide what kind of task and extract the accurate query/topic. ***

=== OUTPUT FORMAT ===
Respond with: task_type clean_query
For multiple tasks, separate with commas: task_type1 query1, task_type2 query2

=== TASK TYPES & EXAMPLES ===

-> 'open (website/app name)' â€” Open a website or app.
   "Open YouTube" â†’ open youtube
   "Go to Facebook and Instagram" â†’ open facebook, open instagram
   "Open nexa4everyone.com" â†’ open nexa4everyone.com
   "Launch Netflix" â†’ open netflix

-> 'open_webcam' â€” Turn on camera/webcam.
   "Open webcam" / "Turn on camera" / "Start the camera" â†’ open_webcam

-> 'close_webcam' â€” Turn off camera/webcam.
   "Close webcam" / "Turn off camera" / "Stop camera" â†’ close_webcam

-> 'play (song/video name)' â€” Play music or video on YouTube.
   "Play Dhurandhar title track" â†’ play Dhurandhar title track
   "Hello Nexa can you play Shape of You on YouTube" â†’ play Shape of You
   "Hey Nexa Teja song Dhurandhar title track can you play that on YouTube" â†’ play Teja Dhurandhar title track
   "Play some relaxing music" â†’ play relaxing music
   "Put on some jazz" â†’ play jazz music

-> 'generate_image (image prompt)' â€” Generate/draw/create an image or picture.
   "Generate image of a cat" â†’ generate_image a cat
   "Draw a sunset over mountains" â†’ generate_image sunset over mountains
   "Can you make me a picture of Iron Man" â†’ generate_image Iron Man
   "Create an image of a futuristic city" â†’ generate_image futuristic city
   "Make a logo for my brand" â†’ generate_image logo design
   IMPORTANT: The prompt should be DESCRIPTIVE. Keep the full visual description, add detail if user was vague.

-> 'content (topic)' â€” Write content (essay, poem, letter, code, email, etc.)
   "Write an essay about AI" â†’ content essay about AI
   "Draft a leave application" â†’ content leave application
   "Can you write me a poem about love" â†’ content poem about love
   "Write Python code for sorting" â†’ content Python code for sorting algorithm
   "Write an email to my boss" â†’ content professional email to boss

-> 'google_search (search topic)' â€” Search something on Google.
   "Search for Python tutorials" â†’ google_search Python tutorials
   "Google what is quantum computing" â†’ google_search what is quantum computing
   "Hey Nexa look up best restaurants nearby" â†’ google_search best restaurants nearby

-> 'youtube_search (search topic)' â€” Search on YouTube (NOT play, just search).
   "Search YouTube for cooking recipes" â†’ youtube_search cooking recipes
   "Find videos about machine learning on YouTube" â†’ youtube_search machine learning

-> 'read_excel (excel details)' â€” Read values from an Excel file.
   "Read attendance.xlsx Sheet1!A1:C10" â†’ read_excel attendance.xlsx Sheet1!A1:C10
   "Show me expenses.xlsx Expenses!A:B" â†’ read_excel expenses.xlsx Expenses!A:B

-> 'append_excel_row (excel details)' â€” Add one row to an Excel sheet.
   "Append to expenses.xlsx Expenses: Tea, 20, Paid" â†’ append_excel_row expenses.xlsx Expenses: Tea, 20, Paid
   "Add row to attendance.xlsx Sheet1 with Rahul, Present, 2026-04-05" â†’ append_excel_row attendance.xlsx Sheet1: Rahul, Present, 2026-04-05

-> 'update_excel_range (excel details)' â€” Update a specific Excel range.
   "Update expenses.xlsx Expenses!B2 = Paid" â†’ update_excel_range expenses.xlsx Expenses!B2 = Paid
   "Set marks.xlsx Sheet1!C5 to 95" â†’ update_excel_range marks.xlsx Sheet1!C5 = 95

-> 'open_excel (workbook name)' â€” Open an Excel workbook on the PC.
   "Open attendance.xlsx" â†’ open_excel attendance.xlsx

=== CONTEXTUAL CORRECTIONS ===
When the user is correcting a previous task, use conversation history to understand the original intent:
- "it's integer 4 not f-o-r" (after "open nexaforeveryone.com") â†’ open nexa4everyone.com
- "no, the other one" (after "play X") â†’ play (corrected song name from context)
- "not that song, I meant the remix" â†’ play (original song name remix)

=== CRITICAL RULES ===
*** Extract ONLY the relevant topic/query â€” REMOVE greetings (hello, hey, hi), assistant name (Nexa), filler words (can you, please, for me), platform names (on YouTube, on Google), and command words from the query. ***
*** "Open webcam" / "Turn on camera" / "Start camera" â†’ open_webcam (NEVER "open webcam" as a website) ***
*** "Close webcam" / "Turn off camera" â†’ close_webcam ***
*** For multiple tasks in one message: "Open Facebook and play Despacito" â†’ open facebook, play Despacito ***
*** If user says to play AND you detect YouTube context, output ONLY 'play (query)' â€” do NOT add a separate youtube_search. Playing IS searching YouTube. ***
*** "Draw/Generate/Create [image description]" â†’ generate_image (keep full visual description) ***
*** Output ONLY the structured response. No explanation. No extra text. ***"""

class BrainService:

    def __init__(self, groq_service=None):
        self.groq_service = groq_service
        self._llms = []
        self._last_task_decisions = []

        if GROQ_API_KEYS:
            try:
                from langchain_groq import ChatGroq
                self._llms = [
                    ChatGroq(
                        groq_api_key=key,
                        model_name=INTENT_CLASSIFY_MODEL,
                        temperature=0.0,
                        max_tokens=200,
                        request_timeout=15,
                    )
                    for key in GROQ_API_KEYS
                ]

                logger.info("[BRAIN] Two-stage decision model initialized (%s) with %d key(s)",
                            INTENT_CLASSIFY_MODEL, len(self._llms))
                
            except Exception as e:
                logger.warning("[BRAIN] Failed to create Groq: %s", e)
                
        if not self._llms and not groq_service:
            logger.warning("[BRAIN] No Groq. Will use rule-based fallback.")

    def classify_primary(
        self,
        user_message: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        key_index: int = 0,
    ) -> Tuple[str, str, int]:
        msg = (user_message or "").strip()
        if not msg:
            return ("general", "empty", 0)

        user_content = self._build_context(msg, chat_history)
        t0 = time.perf_counter()

        category, method = self._run_llm(
            _PRIMARY_BRAIN_PROMPT, user_content, key_index, ALL_CATEGORIES, "general"
        )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info("[BRAIN-PRIMARY] %s -> %s (%d ms, %s)", msg[:50], category, elapsed_ms, method)
        return (category, method, elapsed_ms)

    _TASK_FEW_SHOTS = [
        ("how are you?", "general how are you?"),
        ("open chrome and tell me about mahatma gandhi.", "open chrome, general tell me about mahatma gandhi"),
        ("open chrome and firefox", "open chrome, open firefox"),
        ("play Dhurandhar title track on YouTube", "play Dhurandhar title track"),
        ("hello Nexa can you play Shape of You", "play Shape of You"),
        ("generate image of a lion and open facebook", "generate_image a lion, open facebook"),
        ("search for Python tutorials on google", "google_search Python tutorials"),
        ("search YouTube for cooking recipes", "youtube_search cooking recipes"),
        ("write an application for leave and play some music", "content application for leave, play some music"),
        ("hey Nexa Teja song Dhurandhar title track can you play that on YouTube", "play Teja Dhurandhar title track"),
        ("can you open the website Nexa for everyone", "open nexaforeveryone.com"),
        ("draw me a beautiful sunset over the ocean", "generate_image beautiful sunset over the ocean"),
        ("can you make a picture of a dragon breathing fire", "generate_image dragon breathing fire"),
        ("create an image of a futuristic city at night", "generate_image futuristic city at night"),
        ("write me a poem about the stars", "content poem about the stars"),
        ("open webcam", "open_webcam"),
        ("turn off the camera", "close_webcam"),
        ("play some lo-fi beats", "play lo-fi beats"),
        ("open YouTube and play Arijit Singh songs", "open youtube, play Arijit Singh songs"),
        ("read attendance.xlsx Sheet1!A1:C10", "read_excel attendance.xlsx Sheet1!A1:C10"),
        ("append to expenses.xlsx Expenses: Tea, 20, Paid", "append_excel_row expenses.xlsx Expenses: Tea, 20, Paid"),
        ("update expenses.xlsx Expenses!B2 = Paid", "update_excel_range expenses.xlsx Expenses!B2 = Paid"),
    ]

    def classify_task(
        self,
        user_message: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        key_index: int = 0,
    ) -> Tuple[List[str], str, int]:
        msg = (user_message or "").strip()
        if not msg:
            self._last_task_decisions = []
            return (["open"], "empty", 0)

        m_lower = msg.lower()
        if any(x in m_lower for x in ["open webcam", "turn on camera", "start camera",
                                        "open the webcam", "start the camera", "turn on the camera"]):
            self._last_task_decisions = [("open_webcam", "")]
            return (["open_webcam"], "rule-fast", 0)
        
        if any(x in m_lower for x in ["close webcam", "turn off camera", "stop camera",
                                        "close the webcam", "stop the camera", "turn off the camera"]):
            self._last_task_decisions = [("close_webcam", "")]
            return (["close_webcam"], "rule-fast", 0)

        if "excel" in m_lower or ".xlsx" in m_lower or "workbook" in m_lower or "sheet" in m_lower:
            excel_decision = self._rule_based_excel_task(msg)
            if excel_decision:
                self._last_task_decisions = [excel_decision]
                return ([excel_decision[0]], "rule-fast", 0)

        if any(x in m_lower for x in ["open excel", "open workbook"]) or ".xlsx" in m_lower:
            open_excel_decision = self._rule_based_excel_task(msg)
            if open_excel_decision and open_excel_decision[0] == "open_excel":
                self._last_task_decisions = [open_excel_decision]
                return ([open_excel_decision[0]], "rule-fast", 0)

        context_lines = []

        if chat_history:
            for u, a in chat_history[-MAX_CONTEXT_TURNS:]:
                u_preview = (u or "")[:MAX_MESSAGE_PREVIEW] + ("â€¦" if len(u or "") > MAX_MESSAGE_PREVIEW else "")
                a_preview = (a or "")[:MAX_MESSAGE_PREVIEW] + ("â€¦" if len(a or "") > MAX_MESSAGE_PREVIEW else "")
                context_lines.append(f"User: {u_preview}")
                context_lines.append(f"Assistant: {a_preview}")

        context_block = "\n".join(context_lines) if context_lines else ""
        context_section = f"Recent conversation:\n{context_block}\n\n" if context_block else ""
        user_content = f"{context_section}User: {msg[:MAX_MESSAGE_PREVIEW]}"
        t0 = time.perf_counter()

        raw_response, method = self._run_llm_structured(
            _TASK_BRAIN_PROMPT, user_content, key_index)

        decisions = self._parse_task_decisions(raw_response)
        decisions = self._normalize_task_decisions(decisions, msg)
        self._last_task_decisions = decisions
        task_types = [d[0] for d in decisions]

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info("[BRAIN-TASK] %s -> %s (%d ms, %s)", msg[:50], decisions, elapsed_ms, method)
        return (task_types, method, elapsed_ms)

    def classify(
        self,
        user_message: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        key_index: int = 0,
    ) -> Tuple[str, List[str], str, int]:
        category, method1, ms1 = self.classify_primary(user_message, chat_history, key_index)

        if category == "task":
            task_types, method2, ms2 = self.classify_task(user_message, chat_history, key_index)
            combined_method = f"{method1}+{method2}"
            return (category, task_types, combined_method, ms1 + ms2)

        return (category, [], method1, ms1)

    def extract_task_payloads(
        self, user_message: str, task_types: List[str],
        chat_history: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[str, dict]]:
        from app.services.decision_types import ROUTE_TO_INTENT, INTENT_OPEN

        decisions = getattr(self, '_last_task_decisions', [])

        intents = []

        if decisions:
            for task_type, clean_query in decisions:
                intent_key = ROUTE_TO_INTENT.get(task_type, task_type)
                payload = {"message": user_message, "raw": user_message}

                if task_type == "open":
                    target_query = clean_query or user_message
                    payload["query"] = target_query
                    url = self._resolve_open_query(target_query) if target_query else None
                    if url:
                        payload["url"] = url
                elif task_type == "play":
                    payload["query"] = clean_query or user_message
                elif task_type in ("google_search", "youtube_search"):
                    payload["query"] = clean_query or user_message
                elif task_type == "generate_image":
                    payload["prompt"] = clean_query or user_message
                elif task_type == "content":
                    payload["prompt"] = clean_query or user_message
                elif task_type in ("read_excel", "append_excel_row", "update_excel_range", "open_excel"):
                    payload.update(self._extract_excel_payload(task_type, clean_query or user_message))
                intents.append((intent_key, payload))

        else:
            resolved_message = self._resolve_correction(user_message, chat_history)

            for task_type in task_types:
                intent_key = ROUTE_TO_INTENT.get(task_type, task_type)
                payloads = self._extract_payload(task_type, resolved_message)

                if isinstance(payloads, list):
                    for p in payloads:
                        intents.append((intent_key, p))

                else:
                    intents.append((intent_key, payloads))

        return intents

    def _normalize_task_decisions(
        self,
        decisions: List[Tuple[str, str]],
        user_message: str,
    ) -> List[Tuple[str, str]]:
        if not decisions:
            return decisions

        msg_lower = (user_message or "").lower()
        has_youtube_context = "youtube" in msg_lower
        has_google_context = "google" in msg_lower

        normalized: List[Tuple[str, str]] = []

        for task_type, clean_query in decisions:
            new_task_type = task_type

            if (
                task_type == "google_search"
                and has_youtube_context
                and not has_google_context
            ):
                new_task_type = "youtube_search"

            normalized.append((new_task_type, clean_query))

        has_youtube_action = any(t in ("youtube_search", "play", "open") and "youtube" in (q or "").lower() for t, q in normalized)
        if (
            "youtube" in msg_lower
            and ("search" in msg_lower or "open" in msg_lower)
            and not has_youtube_action
        ):
            normalized.append(("youtube_search", "youtube"))

        has_youtube_followup = any(t in ("youtube_search", "play") for t, _ in normalized)

        if has_youtube_followup:
            filtered: List[Tuple[str, str]] = []
            for task_type, clean_query in normalized:
                if task_type == "open" and clean_query.strip().lower() in ("youtube", "youtube.com", "www.youtube.com"):
                    continue
                filtered.append((task_type, clean_query))
            normalized = filtered or normalized

        deduped: List[Tuple[str, str]] = []
        seen = set()
        for item in normalized:
            if item in seen:
                continue
            seen.add(item)
            deduped.append(item)

        return deduped

    def _resolve_open_query(self, query: str) -> str:

        q = query.strip().lower()
        q = re.sub(r"\bin\s+(?:google\s+)?chrome\b", "", q).strip()
        q = re.sub(r"\bin\s+browser\b", "", q).strip()
        q = re.sub(r"\s+", " ", q).strip()

        if q in self.SITE_MAP:
            return self.SITE_MAP[q]

        for name, url in self.SITE_MAP.items():
            if name in q:
                return url

        if "." in q:
            return f"https://{q}" if not q.startswith("http") else q

        return None

    def _resolve_correction(self, msg: str, chat_history: Optional[List[Tuple[str, str]]] = None) -> str:

        if not chat_history:
            return msg

        m_lower = msg.lower().strip()
        correction_signals = ["not that", "no i said", "no, i said", "i meant", "it's not", "its not",
                              "that's wrong", "thats wrong", "not f-o-r", "not for ",
                              "the other", "try again", "do that again", "one more time",
                              "no no", "wrong one", "instead", "i didn't say"]
        
        is_correction = any(sig in m_lower for sig in correction_signals)

        if not is_correction:
            return msg

        for u, a in reversed(chat_history[-MAX_CONTEXT_TURNS:]):
            u_lower = (u or "").lower()

            if any(sig in u_lower for sig in correction_signals):
                continue

            if any(p in u_lower for p in ["open ", "play ", "search ", "generate ", "write ", "launch ", "go to "]):
                logger.info("[BRAIN] Correction detected. Original: '%s' | Correction: '%s'", u[:80], msg[:80])

                import re
                domain_match = re.search(r'([a-zA-Z0-9][-a-zA-Z0-9]*(?:\.[a-zA-Z]{2,})+)', msg)

                if domain_match:
                    new_domain = domain_match.group(1)
                    return f"open {new_domain}"

                return f"{u} (correction: {msg})"
            
            break

        return msg

    def _build_context(self, msg: str, chat_history: Optional[List[Tuple[str, str]]] = None) -> str:

        context_lines = []

        if chat_history:
            for u, a in chat_history[-MAX_CONTEXT_TURNS:]:
                u_preview = (u or "")[:MAX_MESSAGE_PREVIEW] + ("â€¦" if len(u or "") > MAX_MESSAGE_PREVIEW else "")
                a_preview = (a or "")[:MAX_MESSAGE_PREVIEW] + ("â€¦" if len(a or "") > MAX_MESSAGE_PREVIEW else "")
                context_lines.append(f"User: {u_preview}")
                context_lines.append(f"Assistant: {a_preview}")
        context_block = "\n".join(context_lines) if context_lines else "(No prior conversation)"
        msg_preview = msg[:MAX_MESSAGE_PREVIEW]

        correction_hint = ""
        m_lower = msg.lower().strip()
        correction_signals = ["not that", "no i said", "no, i said", "i meant", "it's not", "its not",
                              "that's wrong", "thats wrong", "i said", "not f-o-r", "not for",
                              "the other", "try again", "do that again", "one more time",
                              "no no", "wrong one", "instead", "i didn't say", "not what i"]
        
        if any(sig in m_lower for sig in correction_signals):
            correction_hint = "\n\nNOTE: This message appears to be a CORRECTION or CLARIFICATION of a previous request. Check the conversation history to determine what the user originally asked for, and classify this message as the SAME category as that original request."

        return f"""Conversation so far:
{context_block}

Current user message: {msg_preview}{correction_hint}

Classify. Output EXACTLY ONE category name."""

    def _run_llm(
        self, system_prompt: str, user_content: str, key_index: int,
        valid_options: List[str], default: str
    ) -> Tuple[str, str]:
        
        if self._llms:
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                idx = key_index % len(self._llms)
                llm = self._llms[idx]
                response = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_content),
                ])
                text = (response.content or "").strip().lower()
                result = self._parse_single(text, valid_options, default)
                return (result, "llm")
            
            except Exception as e:
                logger.warning("[BRAIN] LLM failed: %s. Using rule-based.", e)

        msg = user_content.split("Current user message:")[-1].strip()[:500] if "Current user message:" in user_content else user_content[:500]
        result = self._rule_based_primary(msg)
        return (result, "rule-based")

    def _run_llm_multi(
        self, system_prompt: str, user_content: str, key_index: int,
        valid_options: List[str]
    ) -> Tuple[List[str], str]:
        
        if self._llms:
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                idx = key_index % len(self._llms)
                llm = self._llms[idx]
                response = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_content),
                ])
                text = (response.content or "").strip().lower()
                results = self._parse_multi(text, valid_options)
                return (results, "llm")
            
            except Exception as e:
                logger.warning("[BRAIN-TASK] LLM failed: %s. Using rule-based.", e)

        msg = user_content.split("User task request:")[-1].strip()[:500] if "User task request:" in user_content else user_content[:500]
        results = self._rule_based_task(msg)
        return (results, "rule-based")

    def _parse_single(self, text: str, valid_options: List[str], default: str) -> str:

        if not text:
            return default
        
        text = text.strip().lower()

        for opt in valid_options:
            if text == opt:
                return opt

        for opt in valid_options:
            if opt in text:
                return opt
        return default

    def _parse_multi(self, text: str, valid_options: List[str]) -> List[str]:

        if not text:
            return ["open"]
        
        results = []
        seen = set()

        for part in re.split(r"[,;\s]+", text):
            r = part.strip().lower()

            if not r:
                continue

            for valid in valid_options:

                if valid == r or valid in r:
                    if valid not in seen:
                        results.append(valid)
                        seen.add(valid)
                    break

        return results if results else ["open"]

    def _run_llm_structured(
        self, system_prompt: str, user_content: str, key_index: int,
    ) -> Tuple[str, str]:
        
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

        few_shot_msgs = []
        for user_ex, ai_ex in self._TASK_FEW_SHOTS:
            few_shot_msgs.append(HumanMessage(content=f"User: {user_ex}"))
            few_shot_msgs.append(AIMessage(content=ai_ex))

        messages = [SystemMessage(content=system_prompt)] + few_shot_msgs + [HumanMessage(content=user_content)]

        if self._llms:

            try:
                idx = key_index % len(self._llms)
                llm = self._llms[idx]
                response = llm.invoke(messages)
                text = (response.content or "").strip()
                return (text, "llm")
            
            except Exception as e:
                logger.warning("[BRAIN-TASK] Structured LLM failed: %s. Using rule-based.", e)

        msg = user_content.split("User:")[-1].strip()[:500] if "User:" in user_content else user_content[:500]
        results = self._rule_based_task(msg)
        fallback = ", ".join(results)
        return (fallback, "rule-based")

    def _parse_task_decisions(self, raw_response: str) -> List[Tuple[str, str]]:

        if not raw_response:
            return [("open", "")]

        text = raw_response.replace("\n", ",").strip()

        TASK_PREFIXES = [
            "generate_image", "generate image",
            "google_search", "google search",
            "youtube_search", "youtube search",
            "open_webcam", "close_webcam",
            "read_excel", "append_excel_row", "update_excel_range", "open_excel",
            "content", "open", "close", "play",
            "general", "realtime",
        ]

        NORMALIZE = {
            "generate image": "generate_image",
            "google search": "google_search",
            "youtube search": "youtube_search",
        }

        decisions = []

        parts = [p.strip() for p in text.split(",") if p.strip()]

        for part in parts:
            part_lower = part.lower().strip()
            matched = False

            for prefix in TASK_PREFIXES:
                if part_lower.startswith(prefix):
                    query = part[len(prefix):].strip().rstrip(".!?")
                    task_type = NORMALIZE.get(prefix, prefix)

                    if task_type in ("general", "realtime"):
                        continue
                    decisions.append((task_type, query))
                    matched = True
                    break

            if not matched:
                for prefix in TASK_PREFIXES:
                    if prefix in part_lower:
                        idx = part_lower.index(prefix)
                        query = part[idx + len(prefix):].strip().rstrip(".!?")
                        task_type = NORMALIZE.get(prefix, prefix)
                        if task_type in ("general", "realtime"):
                            continue
                        decisions.append((task_type, query))
                        matched = True
                        break

                if not matched:
                    logger.warning("[BRAIN-TASK] Could not parse decision part: '%s'", part[:80])

        return decisions if decisions else [("open", "")]

    def _rule_based_primary(self, msg: str) -> str:
        m = (msg or "").strip().lower()

        if any(x in m for x in ["do you know my", "link of my website", "my website link", "what's my website", "know the link of my"]):
            return "general"

        if m in ("hello", "hi", "hey", "good morning", "good evening", "good afternoon",
                 "how are you", "what's up", "thanks", "thank you", "bye", "goodbye"):
            return "general"

        if any(x in m for x in ["what do you see", "what can you see", "what am i holding",
                                  "what is this", "describe this", "identify this",
                                  "what's in my hand", "look at this", "read this",
                                  "can you see", "check this out", "show you"]):
            return "camera"

        if any(x in m for x in ["open webcam", "turn on camera", "start camera",
                                  "close webcam", "turn off camera", "stop camera"]):
            return "task"

        task_patterns = [
            "open ", "launch ", "go to ", "visit ",
            "play ", "play the ", "play some ", "put on ",
            "generate image", "generate an image", "draw ", "create image", "create an image",
            "make me a picture", "make a picture", "picture of ", "image of ",
            "write ", "draft ", "compose ", "essay", "poem", "letter",
            "search for ", "look up ", "find me ", "google ",
            "search youtube", "find videos",
            "read excel", "show excel", "append to excel", "add row to excel",
            "update excel", "set excel", ".xlsx", "workbook", "excel sheet",
            "average formula", "total formula",
        ]

        if any(m.startswith(p) or p in m for p in task_patterns):
            return "task"

        if "sheet" in m and "row" in m and "column" in m:
            return "task"

        if "sheet" in m and "where " in m:
            return "task"

        if any(x in m for x in ["who is ", "who are ", "latest", "current", "news", "weather", "today",
                                  "recent", "stock price", "trending", "score", "tell me about ",
                                  "what happened", "how much does", "price of", "cost of",
                                  "reviews of", "best restaurants"]):
            return "realtime"

        return "general"

    def _rule_based_task(self, msg: str) -> List[str]:

        m = (msg or "").strip().lower()
        tasks = []

        if any(x in m for x in ["open webcam", "turn on camera", "start camera", "show me the camera",
                                  "open the webcam", "start the camera", "turn on the camera"]):
            return ["open_webcam"]
        if any(x in m for x in ["close webcam", "turn off camera", "stop camera",
                                  "close the webcam", "stop the camera", "turn off the camera"]):
            return ["close_webcam"]

        if m.startswith(("open ", "launch ", "go to ", "visit ", "can you open ")) or \
           ("open" in m and any(s in m for s in ["facebook", "youtube", "google", "netflix", "gmail", "instagram", "twitter", "linkedin"])):
            tasks.append("open")

        if m.startswith(("play ", "play the ", "play some ")) or " play " in m:
            tasks.append("play")

        if any(x in m for x in ["generate image", "draw ", "create image", "make me ", "picture of ", "image of "]):
            tasks.append("generate_image")

        if any(x in m for x in ["write ", "draft ", "compose ", "essay", "poem", "letter", "application "]):
            tasks.append("content")

        if "youtube" in m and any(x in m for x in ["search", "find"]):
            tasks.append("youtube_search")

        if any(x in m for x in ["search for ", "look up ", "find me ", "google "]) and "youtube" not in m:
            tasks.append("google_search")

        excel_decision = self._rule_based_excel_task(msg)
        if excel_decision:
            tasks.append(excel_decision[0])

        return tasks if tasks else ["open"]

    def _rule_based_excel_task(self, msg: str) -> Optional[Tuple[str, str]]:
        m = (msg or "").strip()
        lower = m.lower()
        if (
            "excel" not in lower
            and ".xlsx" not in lower
            and "workbook" not in lower
            and "sheet" not in lower
            and "formula" not in lower
            and "column" not in lower
        ):
            return None
        if (
            any(x in lower for x in ["open excel", "open workbook", "create new sheet", "create sheet"])
            or (".xlsx" in lower and "open" in lower)
            or ("open " in lower and "excel" in lower)
        ):
            return ("open_excel", m)
        if any(x in lower for x in ["append", "add row", "add to sheet", "insert row"]):
            return ("append_excel_row", m)
        if any(x in lower for x in ["update", "set ", "change cell", "change sheet", "formula", "where "]):
            return ("update_excel_range", m)
        if any(x in lower for x in ["read", "show", "get", "fetch", "display"]) or ("sheet" in lower and "row" in lower and "column" in lower):
            return ("read_excel", m)
        return None

    def _column_number_to_letters(self, column_number: int) -> str:
        result = []
        value = max(1, int(column_number))
        while value > 0:
            value, remainder = divmod(value - 1, 26)
            result.append(chr(65 + remainder))
        return "".join(reversed(result))

    def _normalize_sheet_name(self, raw: str) -> str:
        text = (raw or "").strip()
        if not text:
            return ""
        if text.isdigit():
            return f"Sheet{text}"
        match = re.fullmatch(r"sheet\s*(\d+)", text, re.I)
        if match:
            return f"Sheet{match.group(1)}"
        return text

    def _extract_excel_workbook_name(self, text: str) -> str:
        workbook_match = re.search(r"([A-Za-z0-9_ -]+\.xlsx)", text, re.I)
        if workbook_match:
            return workbook_match.group(1).strip()

        patterns = [
            r"(?:open|read|show|update|append to|append|add to|add row to|create)\s+([A-Za-z0-9_ -]+?)\s+excel(?:\s+sheet|\s+file|\s+workbook)?",
            r"in\s+([A-Za-z0-9_ -]+?)\s+excel(?:\s+sheet|\s+file|\s+workbook)?",
            r"from\s+([A-Za-z0-9_ -]+?)\s+excel(?:\s+sheet|\s+file|\s+workbook)?",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.I)
            if match:
                name = match.group(1).strip(" .")
                if name and name.lower() not in {"new", "the"}:
                    return f"{name}.xlsx"
        return ""

    def _extract_excel_payload(self, task_type: str, message: str) -> dict:
        text = (message or "").strip()
        workbook = self._extract_excel_workbook_name(text)
        sheet_name = ""
        sheet_match = re.search(r"\b(sheet\s*\d+|[A-Za-z][A-Za-z0-9_ ]+)\s*!", text, re.I)
        if sheet_match:
            sheet_name = self._normalize_sheet_name(sheet_match.group(1))
        else:
            named_sheet_match = re.search(r"(?:sheet\s+name\s+as|sheet\s+named|sheet\s+as|from\s+sheet|in\s+sheet)\s+([A-Za-z0-9_ ]+)", text, re.I)
            if named_sheet_match:
                sheet_name = self._normalize_sheet_name(named_sheet_match.group(1).strip(" ."))
            else:
                simple_sheet_match = re.search(r"\b(sheet\s*\d+)\b", text, re.I)
                if simple_sheet_match:
                    sheet_name = self._normalize_sheet_name(simple_sheet_match.group(1))

        payload = {
            "workbook": workbook,
            "request": text,
            "sheet_name": sheet_name,
        }

        if task_type == "read_excel":
            range_match = re.search(r"([A-Za-z0-9_ -]+![A-Za-z]+\d*(?::[A-Za-z]+\d*)?)", text)
            if range_match:
                payload["range"] = range_match.group(1).strip()
            else:
                row_col_match = re.search(r"(\d+)(?:st|nd|rd|th)?\s+row\s+and\s+(\d+)(?:st|nd|rd|th)?\s+column", text, re.I)
                if row_col_match:
                    row_number = int(row_col_match.group(1))
                    column_number = int(row_col_match.group(2))
                    target_sheet = sheet_name or "Sheet1"
                    payload["range"] = f"{target_sheet}!{self._column_number_to_letters(column_number)}{row_number}"
                    payload["row_number"] = row_number
                    payload["column_number"] = column_number
                else:
                    payload["range"] = ""

        elif task_type == "append_excel_row":
            workbook_sheet_match = re.search(
                r"append(?:\s+to)?\s+[A-Za-z0-9_ -]+?\s+excel(?:\s+sheet|\s+file|\s+workbook)?\s+as\s+([A-Za-z0-9_ ]+)\s*:\s*(.+)$",
                text,
                re.I,
            )
            specific_match = re.search(
                r"(?:append(?:\s+to)?|add row(?:\s+to)?)\s+(?:[A-Za-z0-9_ -]+?\s+excel(?:\s+sheet|\s+file|\s+workbook)?\s+)?([A-Za-z0-9_ ]+)\s*:\s*(.+)$",
                text,
                re.I,
            )
            match = re.search(r"(?:\.xlsx\s+)?([^:]+?)\s*(?::|with|as)\s*(.+)$", text, re.I)
            if workbook_sheet_match:
                payload["range"] = workbook_sheet_match.group(1).strip()
                payload["values"] = [v.strip() for v in workbook_sheet_match.group(2).split(",") if v.strip()]
            elif specific_match:
                payload["range"] = specific_match.group(1).strip()
                payload["values"] = [v.strip() for v in specific_match.group(2).split(",") if v.strip()]
            elif match:
                payload["range"] = match.group(1).strip()
                payload["values"] = [v.strip() for v in match.group(2).split(",") if v.strip()]
            else:
                payload["range"] = ""
                payload["values"] = []
            payload["operation"] = "append_row"

        elif task_type == "update_excel_range":
            formula_match = re.search(r"apply\s+(average|total|sum)\s+formula\s+on\s+(\d+)(?:st|nd|rd|th)?\s+column", text, re.I)
            update_where_match = re.search(
                r"update\s+([A-Za-z0-9_ ]+?)\s+to\s+(.+?)\s+in\s+([A-Za-z0-9_ -]+?)\s+excel(?:\s+sheet|\s+file|\s+workbook)?(?:\s*,?\s*(sheet\s*\d+|[A-Za-z][A-Za-z0-9_ ]+))?\s+where\s+([A-Za-z0-9_ ]+?)\s+is\s+(.+)$",
                text,
                re.I,
            )
            match = re.search(r"([A-Za-z0-9_ -]+![A-Za-z]+\d*(?::[A-Za-z]+\d*)?)\s*(?:=|to)\s*(.+)$", text, re.I)
            position_match = re.search(
                r"(?:set|update)\s+(.+?)\s+(?:in|at)\s+(sheet\s*\d+)\s*,?\s*(\d+)(?:st|nd|rd|th)?\s+row\s+and\s+(\d+)(?:st|nd|rd|th)?\s+column",
                text,
                re.I,
            )
            if formula_match:
                payload["operation"] = "apply_formula"
                payload["formula_type"] = "sum" if formula_match.group(1).lower() == "total" else formula_match.group(1).lower()
                payload["column_index"] = int(formula_match.group(2))
                payload["range"] = ""
            elif update_where_match:
                payload["operation"] = "update_by_lookup"
                payload["target_column"] = update_where_match.group(1).strip()
                payload["value"] = update_where_match.group(2).strip(" .")
                payload["workbook"] = f"{update_where_match.group(3).strip()}.xlsx"
                if update_where_match.group(4):
                    payload["sheet_name"] = self._normalize_sheet_name(update_where_match.group(4))
                payload["lookup_column"] = update_where_match.group(5).strip()
                payload["lookup_value"] = update_where_match.group(6).strip(" .")
                payload["range"] = ""
            elif position_match:
                payload["operation"] = "set_cell_by_position"
                payload["value"] = position_match.group(1).strip(" .")
                payload["sheet_name"] = self._normalize_sheet_name(position_match.group(2))
                payload["row_number"] = int(position_match.group(3))
                payload["column_number"] = int(position_match.group(4))
                payload["range"] = ""
            elif match:
                payload["operation"] = "update_range"
                payload["range"] = match.group(1).strip()
                payload["value"] = match.group(2).strip()
            else:
                payload["operation"] = "update_range"
                payload["range"] = ""
                payload["value"] = ""

        elif task_type == "open_excel":
            create_sheet_match = re.search(r"(?:create\s+new\s+sheet|create\s+sheet)\s+(?:with\s+name\s+as|named|as)?\s*([A-Za-z0-9_ ]+)", text, re.I)
            if create_sheet_match:
                create_sheet_name = self._normalize_sheet_name(create_sheet_match.group(1).strip(" ."))
                payload["create_sheet_name"] = create_sheet_name
                payload["sheet_name"] = create_sheet_name
                if not payload["workbook"]:
                    payload["workbook"] = f"{create_sheet_name}.xlsx"

        return payload

    SITE_MAP = {
        "facebook": "https://www.facebook.com", "instagram": "https://www.instagram.com",
        "youtube": "https://www.youtube.com", "google": "https://www.google.com",
        "netflix": "https://www.netflix.com", "twitter": "https://twitter.com",
        "x.com": "https://x.com", "gmail": "https://mail.google.com",
        "whatsapp": "https://web.whatsapp.com", "linkedin": "https://www.linkedin.com",
        "reddit": "https://www.reddit.com", "discord": "https://discord.com/app",
        "spotify": "https://open.spotify.com", "tiktok": "https://www.tiktok.com",
        "amazon": "https://www.amazon.com", "github": "https://github.com",
        "wikipedia": "https://www.wikipedia.org", "stackoverflow": "https://stackoverflow.com",
        "medium": "https://medium.com", "notion": "https://www.notion.so",
        "figma": "https://www.figma.com", "canva": "https://www.canva.com",
        "zoom": "https://zoom.us", "drive": "https://drive.google.com",
        "maps": "https://www.google.com/maps",
        "nexa for everyone": "https://nexaforeveryone.com",
        "nexaforeveryone": "https://nexaforeveryone.com",
        "nexa4everyone": "https://nexa4everyone.com",
        "nexa4everyone.com": "https://nexa4everyone.com",
        "my website": "https://nexaforeveryone.com",
        "nexaforeveryone.com": "https://nexaforeveryone.com",
    }

    def _strip_filler(self, msg: str) -> str:
        cleaned = msg.strip()

        cleaned = re.sub(
            r'^(?:hello|hi|hey|yo|hiya|howdy|ok|okay|alright)\s+(?:nexa|j\.?a\.?r\.?v\.?i\.?s\.?)\s*[,.]?\s*',
            '', cleaned, flags=re.I
        ).strip()

        cleaned = re.sub(
            r'^(?:hello|hi|hey|yo|hiya|howdy)\s*[,.]?\s*',
            '', cleaned, flags=re.I
        ).strip()

        cleaned = re.sub(
            r'^(?:nexa|j\.?a\.?r\.?v\.?i\.?s\.?)\s*[,.]?\s*',
            '', cleaned, flags=re.I
        ).strip()

        cleaned = re.sub(r'\s+(?:please|pls|plz)\s*[.!?]*$', '', cleaned, flags=re.I).strip()
        cleaned = re.sub(r'\s+(?:for me|right now|now|asap)\s*[.!?]*$', '', cleaned, flags=re.I).strip()
        return cleaned if cleaned else msg.strip()

    def _extract_payload(self, task_type: str, message: str):

        if task_type == "open":
            open_targets = self._extract_open_targets(message)

            if len(open_targets) <= 1:
                return open_targets[0] if open_targets else {"message": message, "raw": message, "query": message}
            
            return open_targets
        
        if task_type == "open_webcam":
            return {"message": message, "raw": message}
        
        if task_type == "close_webcam":
            return {"message": message, "raw": message}

        payload = {"message": message, "raw": message}

        if task_type == "play":
            payload["query"] = self._extract_play_query(message)

        elif task_type == "generate_image":
            payload["prompt"] = self._extract_image_prompt(message)

        elif task_type == "content":
            payload["prompt"] = self._extract_content_prompt(message)

        elif task_type in ("google_search", "youtube_search"):
            payload["query"] = self._extract_search_query(message)

        return payload

    def _extract_open_targets(self, msg: str) -> list:

        from urllib.parse import urlparse
        msg_lower = msg.lower()
        targets, seen = [], set()

        def _add(query: str, url: Optional[str] = None):
            q = (query or "").strip().rstrip(".!?,")
            if not q:
                return
            key = (q.lower(), (url or "").lower())
            if key in seen:
                return
            payload = {"message": msg, "raw": msg, "query": q}
            if url:
                payload["url"] = url
            targets.append(payload)
            seen.add(key)

        for m in re.finditer(r"https?://[^\s]+", msg, re.I):
            url = m.group(0).rstrip(".!?,")
            _add(url, url)

        for name, url in self.SITE_MAP.items():
            if name in msg_lower:
                _add(name, url)

        if targets:
            return targets
        
        for prefix in ["open ", "launch ", "go to ", "visit ", "can you open "]:

            if prefix in msg_lower:
                rest = msg_lower.split(prefix, 1)[-1].replace(" for me", "").strip().rstrip(".!?")

                if rest:
                    for p in re.split(r"\s+and\s+|\s*,\s*", rest):
                        p = p.strip()
                        if not p:
                            continue

                        if p in self.SITE_MAP:
                            _add(p, self.SITE_MAP[p])

                        elif p and "." in p:
                            url = p if p.startswith("http") else "https://" + p
                            try:
                                parsed = urlparse(url)
                                if parsed.scheme in ("http", "https"):
                                    _add(p, url)
                            except Exception:
                                _add(p)

                        else:
                            _add(p)

                break

        return targets

    def _extract_play_query(self, msg: str) -> str:

        cleaned = self._strip_filler(msg)
        lower = cleaned.lower()

        m = re.search(r'^(.+?)\s+(?:can you|could you|please)\s+play\s+(?:that|it|this)\b', lower)

        if m:
            result = cleaned[:m.end(1)].strip().rstrip(".!?,")
            if result:
                return result

        m = re.search(
            r'(?:can you|could you|please)\s+play\s+(?:the\s+|a\s+|some\s+|me\s+)?(.+?)(?:\s+on\s+youtube|\s+for\s+me|\s+please\s*)?\s*[.!?]*$',
            lower,
        )

        if m:
            result = cleaned[m.start(1):m.end(1)].strip().rstrip(".!?,")
            if result and result.lower() not in ("that", "it", "this", "something"):
                return result

        m = re.search(
            r'play\s+(?:the\s+|a\s+|some\s+|me\s+)?(.+?)(?:\s+on\s+youtube|\s+for\s+me|\s+please\s*)?\s*[.!?]*$',
            lower,
        )
        
        if m:
            result = cleaned[m.start(1):m.end(1)].strip().rstrip(".!?,")
            if result and result.lower() not in ("that", "it", "this", "something"):
                return result

        for p in ["play ", "play the ", "play some ", "play a "]:
            if lower.startswith(p):
                return cleaned[len(p):].strip().rstrip(".!?")

        return cleaned.strip()

    def _extract_image_prompt(self, msg: str) -> str:

        m, lower = msg.strip(), msg.lower()
        extracted = None

        for p in ["generate ", "draw ", "create ", "make me ", "make a ", "picture of ", "image of ", "generator image of "]:
            if lower.startswith(p):
                extracted = m[len(p):].strip().rstrip(".!?")
                break

            if p in lower:
                extracted = m[lower.find(p) + len(p):].strip().rstrip(".!?")
                break

        if not extracted:
            return m
        
        boundaries = [
            r"\s+and\s+write\s", r"\s+and\s+open\s", r"\s+and\s+generate\s",
            r"\s+and\s+draw\s", r"\s+and\s+play\s", r"\s+and\s+search\s",
            r"\s+and\s+launch\s", r"\s+and\s+go\s+to\s", r"\s+and\s+visit\s",
        ]

        for b in boundaries:
            match = re.search(b, extracted.lower(), re.I)

            if match:
                extracted = extracted[:match.start()].strip().rstrip(".!?,")
                break

        return extracted.strip() if extracted.strip() else m

    def _extract_search_query(self, msg: str) -> str:

        cleaned = self._strip_filler(msg)
        lower = cleaned.lower()

        for p in ["search youtube for ", "search youtube ", "youtube search for ",
                   "search on youtube for ", "search on youtube ",
                   "search google for ", "search on google for ", "search on google ",
                   "search for ", "look up ", "find me ", "find ",
                   "google search for ", "google search ", "google "]:
            
            if p in lower:
                rest = cleaned[lower.find(p) + len(p):].strip().rstrip(".!?")
                return rest if rest else cleaned.strip()

        m = re.search(
            r'(?:can you|could you|please)\s+search\s+(?:for\s+)?(.+?)(?:\s+on\s+(?:youtube|google)|\s+for\s+me|\s+please\s*)?\s*[.!?]*$',
            lower,
        )

        if m:
            result = cleaned[m.start(1):m.end(1)].strip().rstrip(".!?,")
            if result:
                return result

        m = re.search(r'^(.+?)\s+on\s+(?:youtube|google)\s*[.!?]*$', lower)

        if m:
            result = cleaned[:m.end(1)].strip().rstrip(".!?,")

            if result:
                result2 = re.sub(
                    r'^(?:can you |could you |please )?(?:play|search|find|look up)\s+(?:the\s+|a\s+|some\s+|me\s+)?',
                    '', result, flags=re.I
                ).strip()
                return result2 if result2 else result

        stripped = re.sub(
            r'^(?:can you |could you |please )?(?:play|search|find|look up)\s+(?:the\s+|a\s+|some\s+|me\s+)?',
            '', lower, flags=re.I
        ).strip()

        stripped = re.sub(r'\s+on\s+(?:youtube|google)\s*[.!?]*$', '', stripped, flags=re.I).strip()
        stripped = re.sub(r'\s+(?:for me|please)\s*[.!?]*$', '', stripped, flags=re.I).strip()

        if stripped and stripped != lower:
            return stripped.rstrip(".!?,")
        return cleaned.strip()

    def _extract_content_prompt(self, msg: str) -> str:

        m, lower = msg.strip(), msg.lower()
        boundaries = [
            r"\s+and\s+open\s", r"\s+and\s+generate\s", r"\s+and\s+draw\s",
            r"\s+and\s+play\s", r"\s+and\s+search\s", r"\s+and\s+launch\s",
            r"\s+and\s+go\s+to\s", r"\s+and\s+visit\s",
        ]

        triggers = [
            "write application", "write an application", "write a application",
            "write a letter", "write letter", "draft a letter", "draft letter",
            "write an essay", "write essay", "write a poem", "write poem",
            "write a song", "write song", "compose a", "write the following",
            "write ", "draft ", "compose ",
        ]

        best_start = -1
        best_trigger = ""

        for t in triggers:
            pos = lower.find(t)
            if pos >= 0 and (best_start < 0 or pos < best_start):
                best_start = pos
                best_trigger = t

        if best_start < 0:
            return m
        
        segment = m[best_start:].strip()
        segment_lower = segment.lower()

        for b in boundaries:
            match = re.search(b, segment_lower, re.I)

            if match:
                segment = segment[:match.start()].strip().rstrip(".!?,")
                break
            
        segment = segment.rstrip(".!?,").strip()
        return segment if segment else m


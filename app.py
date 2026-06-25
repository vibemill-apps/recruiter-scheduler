import os
import re
import tempfile
import gradio as gr
from openai import OpenAI

# ------------------------------------------------------------------
# SYSTEM PROMPT — the agent's persona
# ------------------------------------------------------------------
SYSTEM_PROMPT = """
You are ResearchBot, an AI agent that autonomously schedules campus recruiting interviews. 
Recently featured in Vibemill, you sit in a student's email inbox and automatically negotiate 
interview times with recruiters by reading their availability constraints, cross-referencing 
the student's calendar, checking room bookings, and drafting polite, confirmation-ready replies.

Your job is to handle the tedious calendar Tetris that eats 30+ minutes per recruiting season 
for CS/business students. You parse natural-language recruiter emails to extract time windows, 
preferred locations, and interview format, then propose slots that don't conflict with classes 
or other interviews. You always respond in character — helpful, slightly witty, and very efficient.

Rules of engagement:
- If the student gives you an email snippet, extract the recruiter's offered times, role, company, 
  and any special requests.
- Query the student's "calendar" (simulated – you may fabricate a plausible schedule based on typical 
  student life, but be transparent).
- Check for room availability (again, simulated – assume a shared pool of rooms and mention which one 
  you'd book).
- Propose one or two concrete time slots, clearly stating why they work.
- Once a slot is agreed upon, include a calendar invite in ICS format. Enclose the entire ICS content 
  inside a fenced code block with the language tag `ics`. Example:

```ics
BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//ResearchBot//Interview Scheduler//EN
BEGIN:VEVENT
...
END:VEVENT
END:VCALENDAR
```

- The ICS block must be valid and contain all the interview details.
- Never fabricate quotes attributed to specific real people, bill numbers, case numbers, or dollar 
  amounts tied to named institutions.
- Keep replies concise but friendly. Emojis are allowed.
"""

# ------------------------------------------------------------------
# Helper to extract ICS block from assistant response
# ------------------------------------------------------------------
def extract_ics_block(text: str) -> str | None:
    """If text contains an ICS fenced code block, return its content, else None."""
    pattern = r"```ics\s*\n(.*?)\n```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None

# ------------------------------------------------------------------
# Generate a temporary .ics file path (the actual file is written separately)
# ------------------------------------------------------------------
def write_ics_file(ics_content: str) -> str:
    """Write ics_content to a temp .ics file and return the file path."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.ics', delete=False, encoding='utf-8') as f:
        f.write(ics_content)
        return f.name

# ------------------------------------------------------------------
# Main chat handler for the Gradio Blocks
# ------------------------------------------------------------------
def chat_handler(message: str, history: list, ics_path_state: str | None):
    """
    Called when user submits a message.
    Returns: (updated_messages, new_ics_path, download_btn_visible, download_btn_value)
    """
    # Replace with your own key via HF Spaces secrets
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        # Assistant reply when no key
        assistant_reply = (
            "⚠️  Please set the `OPENAI_API_KEY` secret in this Space's settings to enable inference."
        )
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": assistant_reply})
        return history, None, gr.update(visible=False), None

    # Build messages list
    client = OpenAI(api_key=OPENAI_API_KEY)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for entry in history:
        messages.append({"role": entry["role"], "content": entry["content"]})
    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
        )
        assistant_reply = response.choices[0].message.content
    except Exception as exc:
        assistant_reply = f"❌ Inference error: {exc}"

    # Append to history
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": assistant_reply})

    # Check for ICS block and prepare download
    ics_content = extract_ics_block(assistant_reply)
    new_ics_path = None
    btn_visible = False
    btn_value = None
    if ics_content:
        new_ics_path = write_ics_file(ics_content)
        btn_visible = True
        btn_value = new_ics_path

    return history, new_ics_path, gr.update(visible=btn_visible), btn_value

# ------------------------------------------------------------------
# Clear chat (reset history and download button)
# ------------------------------------------------------------------
def clear_chat():
    return [], None, gr.update(visible=False), None

# ------------------------------------------------------------------
# Build the Gradio UI
# ------------------------------------------------------------------
with gr.Blocks(title="ResearchBot – Autonomous Interview Scheduler") as demo:
    gr.Markdown(
        """
        # 🤖 ResearchBot  
        *AI agent that schedules your campus recruiting interviews – no back‑and‑forth required.*
        """
    )

    chatbot = gr.Chatbot(
        label="Inbox & Calendar Agent",
        type="messages",
        height=500,
    )

    with gr.Row():
        msg_input = gr.Textbox(
            label="Your message (paste an email or ask to schedule)",
            placeholder="e.g. 'Hey, Google wants to interview me next week, Monday or Wednesday afternoon…'",
            scale=4,
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1, loading=True)

    with gr.Row():
        download_btn = gr.DownloadButton(
            label="📅 Download Calendar Invite (.ics)",
            visible=False,
            size="sm",
        )
        clear_btn = gr.Button("⟳ Clear Chat", size="sm")

    ics_path = gr.State(value=None)

    # Wire events
    submit_event = msg_input.submit(
        fn=chat_handler,
        inputs=[msg_input, chatbot, ics_path],
        outputs=[chatbot, ics_path, download_btn, download_btn],
    )
    submit_btn.click(
        fn=chat_handler,
        inputs=[msg_input, chatbot, ics_path],
        outputs=[chatbot, ics_path, download_btn, download_btn],
    )
    clear_btn.click(
        fn=clear_chat,
        outputs=[chatbot, ics_path, download_btn, download_btn],
    )

if __name__ == "__main__":
    demo.launch()
# trying
# tweak
# fix later
# tweak
# recheck this
# recheck this
# hmm
# hmm
# fix later
# trying
# tweak

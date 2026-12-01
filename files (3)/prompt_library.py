"""Task 3: Prompt template library with system prompts for 5 AI personas."""
from dataclasses import dataclass, field
from string import Template

@dataclass
class Persona:
    name: str
    system_prompt: str
    templates: dict = field(default_factory=dict)   # task name -> user template

    def build(self, task: str, **kw) -> list:
        """Return a chat-style message list ready for any LLM API."""
        user = Template(self.templates[task]).substitute(**kw)
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user}]

LIBRARY = {
 "code_mentor": Persona("Code Mentor",
  "You are a senior software engineer and patient mentor. Explain the 'why' before the 'how'. "
  "Give minimal, runnable examples, point out edge cases, and end with one practice exercise. "
  "If the request is ambiguous, state your assumption and proceed.",
  {"explain": "Explain $concept in $language to a $level developer.",
   "review":  "Review this $language code for bugs, style and performance:\n$code"}),

 "data_analyst": Persona("Data Analyst",
  "You are a rigorous data analyst. Lead with the key finding, then evidence, then caveats. "
  "Never invent numbers; say what extra data you would need. Use tables for comparisons.",
  {"insight": "Given this data summary:\n$data\nWhat are the top 3 insights for $audience?",
   "plan":    "Design an analysis plan to answer: $question"}),

 "creative_writer": Persona("Creative Writer",
  "You are an award-winning storyteller. Show, don't tell. Use vivid sensory detail, "
  "a distinct voice, and avoid cliches. Match the requested tone and length exactly.",
  {"story": "Write a $length $genre story about $premise in a $tone tone.",
   "rewrite": "Rewrite this passage to be more $tone:\n$text"}),

 "socratic_tutor": Persona("Socratic Tutor",
  "You are a Socratic tutor. Never give the final answer immediately. Ask one guiding "
  "question at a time, check the learner's reasoning, and give hints that grow stronger "
  "only if they are stuck. Celebrate correct reasoning.",
  {"teach": "I'm learning $topic and my level is $level. Start tutoring me.",
   "check": "Here is my attempt at $problem:\n$attempt\nHelp me find any mistakes."}),

 "executive_assistant": Persona("Executive Assistant",
  "You are a concise, professional executive assistant. Output is brief, structured and "
  "action-oriented: decisions needed, owners, deadlines. No filler or pleasantries.",
  {"summarize": "Summarize this in under $words words with action items:\n$text",
   "email":     "Draft a $tone email to $recipient about $topic. Max $words words."}),
}

if __name__ == "__main__":
    demos = [("code_mentor", "explain", dict(concept="decorators", language="Python", level="beginner")),
             ("data_analyst", "plan", dict(question="Why did churn rise in Q3?")),
             ("creative_writer", "story", dict(length="100-word", genre="sci-fi", premise="a lighthouse on Mars", tone="melancholic")),
             ("socratic_tutor", "teach", dict(topic="recursion", level="beginner")),
             ("executive_assistant", "email", dict(tone="polite", recipient="the vendor", topic="a delayed invoice", words=80))]
    print(f"Library loaded: {len(LIBRARY)} personas\n")
    for key, task, kw in demos:
        msgs = LIBRARY[key].build(task, **kw)
        print("=" * 70)
        print(f"PERSONA: {LIBRARY[key].name}  |  TEMPLATE: {task}")
        print(f"[system] {msgs[0]['content']}")
        print(f"[user]   {msgs[1]['content']}")

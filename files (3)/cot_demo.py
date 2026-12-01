"""Task 4: Chain-of-thought demo. Compares direct vs step-by-step prompting.
Run with:  pip install anthropic && export ANTHROPIC_API_KEY=...  && python cot_demo.py"""
import anthropic

PROBLEM = ("A shop sells pens at $3 each. Buy 4 or more and every pen is 20% off. "
           "Sara buys 6 pens and pays with a $20 note. How much change does she get?")

DIRECT = PROBLEM + "\nAnswer with only the final number."
COT = (PROBLEM + "\nSolve this step by step. Label each step (Step 1, Step 2, ...), "
       "show the arithmetic, verify the result, then give 'Final answer: $X'.")

def ask(prompt, model="claude-sonnet-4-6"):
    client = anthropic.Anthropic()
    r = client.messages.create(model=model, max_tokens=600,
                               messages=[{"role": "user", "content": prompt}])
    return r.content[0].text

if __name__ == "__main__":
    print("DIRECT:\n", ask(DIRECT), "\n")
    print("CHAIN OF THOUGHT:\n", ask(COT))

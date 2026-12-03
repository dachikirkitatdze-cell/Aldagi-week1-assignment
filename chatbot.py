from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

config = types.GenerateContentConfig(
    system_instruction="შენ ხარ დამხმარე ასისტენტი. უპასუხე მოკლედ და გასაგებად ქართულ ენაზე.",
    temperature=0.3,
)

history = []

print("ჩატბოტი ჩაირთო! (ბრძანებები: '/clear' - ისტორიის გასუფთავება, '/exit' - გასვლა)\n")

while True:
    user_input = input("თქვენ: ").strip()
    if not user_input:
        continue

    if user_input.lower() == "/exit":
        print("ნახვამდის!")
        break

    if user_input.lower() == "/clear":
        history.clear()
        print("--- საუბრის ისტორია გასუფთავდა ---\n")
        continue

    history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=history,
        config=config,
    )

    print(f"ასისტენტი: {response.text}\n")

    history.append(
        types.Content(role="model", parts=[types.Part.from_text(text=response.text)])
    )
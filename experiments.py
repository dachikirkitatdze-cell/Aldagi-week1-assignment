import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

def run_temperature_experiment():
    print("=" * 60)
    print("2. TEMPERATURE-ის ექსპერიმენტი")
    print("=" * 60)

    questions = [
        "რა არის საქართველოს დედაქალაქი? უპასუხე ერთი წინადადებით.",
        "ერთი წინადადებით ახსენი, რა არის API.",
        "მოიფიქრე ერთწინადადებიანი სლოგანი ყავის მაღაზიისთვის.",
    ]
    temperatures = [0.0, 0.5, 1.0]

    for q_idx, question in enumerate(questions, start=1):
        print(f"\nკითხვა {q_idx}: {question}")
        for temp in temperatures:
            print(f"  --- temperature = {temp} ---")
            for run in range(1, 4):
                response = client.models.generate_content(
                    model=MODEL,
                    contents=question,
                    config=types.GenerateContentConfig(
                        temperature=temp,
                        max_output_tokens=100,
                    ),
                )
                print(f"ცდა {run}: {response.text.strip()}")
                time.sleep(4.5)
                
def run_token_analysis():
    print("\n" + "=" * 60)
    print("3. ტოკენების ანალიზი (ქართული vs ინგლისური)")
    print("=" * 60)

    sentence_pairs = [
        ("გამარჯობა, როგორ ხარ დღეს?", "Hello, how are you today?"),
        ("ხელოვნური ინტელექტი სწრაფად ვითარდება.", "Artificial intelligence is developing rapidly."),
        ("დაზღვევა ფარავს გადაუდებელ სამედიცინო ხარჯებს.", "Insurance covers emergency medical expenses."),
        ("დღეს თბილისში მზიანი და თბილი ამინდია.", "Today in Tbilisi the weather is sunny and warm."),
        (
            "პროგრამირების სწავლა მოითხოვს ყოველდღიურ პრაქტიკას და მოთმინებას.",
            "Learning programming requires daily practice and patience.",
        ),
    ]

    total_ka = 0
    total_en = 0

    for idx, (ka, en) in enumerate(sentence_pairs, start=1):
        ka_tokens = client.models.count_tokens(model=MODEL, contents=ka).total_tokens
        en_tokens = client.models.count_tokens(model=MODEL, contents=en).total_tokens
        ratio = round(ka_tokens / en_tokens, 2)

        total_ka += ka_tokens
        total_en += en_tokens

        print(f"\nწინადადება {idx}:")
        print(f"  KA ({ka_tokens} ტოკენი): {ka}")
        print(f"  EN ({en_tokens} ტოკენი): {en}")
        print(f"  სხვაობა: ქართული {ratio}-ჯერ მეტ ტოკენს იყენებს")

    print(f"\nჯამი: ქართული = {total_ka} ტოკენი | ინგლისური = {total_en} ტოკენი "
          f"(საშუალოდ {round(total_ka / total_en, 2)}x)")

def run_cost_estimation():
    print("\n" + "=" * 60)
    print("4. ხარჯის შეფასება (10-შეტყობინებიანი დიალოგი)")
    print("=" * 60)

    user_messages = [
        "გამარჯობა, მინდა სამოგზაურო დაზღვევა.",
        "იტალიაში მივდივარ 7 დღით.",
        "რა ღირს სტანდარტული პაკეტი?",
        "ბარგის დაკარგვა შედის?",
        "და რეისის გადადება?",
        "როგორ გავაფორმო ონლაინ?",
        "რა საბუთები მჭირდება?",
        "გადახდა ბარათით შეიძლება?",
        "პოლისი მეილზე მომივა?",
        "მადლობა დახმარებისთვის!",
    ]

    history = []
    total_input_tokens = 0
    total_output_tokens = 0

    for turn, msg in enumerate(user_messages, start=1):
        history.append(types.Content(role="user", parts=[types.Part.from_text(text=msg)]))

        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction="უპასუხე მოკლედ, მაქსიმუმ 1-2 წინადადებით.",
                temperature=0.3,
            ),
        )

        usage = response.usage_metadata
        in_tok = usage.prompt_token_count
        out_tok = usage.candidates_token_count

        total_input_tokens += in_tok
        total_output_tokens += out_tok

        print(f"მესიჯი {turn:2d}: Input = {in_tok:4d} ტოკენი | Output = {out_tok:4d} ტოკენი")

        history.append(types.Content(role="model", parts=[types.Part.from_text(text=response.text)]))
        time.sleep(4.5)

    INPUT_PRICE_PER_1M = 0.30
    OUTPUT_PRICE_PER_1M = 2.50

    input_cost = (total_input_tokens / 1_000_000) * INPUT_PRICE_PER_1M
    output_cost = (total_output_tokens / 1_000_000) * OUTPUT_PRICE_PER_1M
    total_cost = input_cost + output_cost

    print("\n--- შეჯამება ---")
    print(f"სულ Input ტოკენი (ისტორიის ჩათვლით): {total_input_tokens}")
    print(f"სულ Output ტოკენი: {total_output_tokens}")
    print(f"Input ხარჯი:  ${input_cost:.6f}")
    print(f"Output ხარჯი: ${output_cost:.6f}")
    print(f"ჯამური ხარჯი 10-მესიჯიან საუბარზე: ${total_cost:.6f}")


if __name__ == "__main__":
    run_temperature_experiment()
    run_token_analysis()
    run_cost_estimation()
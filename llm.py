import warnings
warnings.filterwarnings("ignore")
from openai import OpenAI


def generate(prompt):

    client = OpenAI(
        base_url="",
        api_key="",
    )

    completion = client.chat.completions.create(
        model="meta-llama/Llama-4-Scout-17B-16E-Instruct:novita",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                ]
            }
        ],
    )
    output = completion.choices[0].message.content
    return output

from transformers import pipeline

pipe = pipeline("text-generation", model="ibm-granite/granite-4.0-350m")
messages = [
    {"role": "user", "content": "Who are you?"},
]
pipe(messages)

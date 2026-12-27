from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-350m")
model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-350m", device_map="auto")
messages = [
    {"role": "user", "content": "Write a commandline assistant program like redhat light assistance using python and configure to connct to local model and create a detailed plan and step by step implementation"},
]
inputs = tokenizer.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]))

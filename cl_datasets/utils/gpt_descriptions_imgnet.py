import openai
import json
from tenacity import retry, wait_random_exponential, stop_after_attempt
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import time
# from openai.error import RateLimitError
openai.api_key = 'YOUR_OPENAI_API_KEY'
vowel_list = ['a', 'e', 'i', 'o', 'u']
# Function to generate description using OpenAI GPT
@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(10))
def generate_description_openai(class_name):
    article = 'an' if class_name[0] in vowel_list else 'a'
    prompt = f"Describe what {article} {class_name} looks like in one line. Describe its visual features so it can be identified in images."

    # try:
    response = openai.Completion.create(
        model="gpt-3.5-turbo-instruct",
        prompt=prompt,
        temperature=0.99,
        max_tokens=50,
        n=1,
        stop="."
    )
    # except RateLimitError:
    #     print("Hit rate limit. Waiting 15 seconds.")
    #     time.sleep(15)
    #     response = openai.Completion.create(
    #         model="gpt-3.5-turbo-instruct",
    #         prompt=prompt,
    #         temperature=0.99,
    #         max_tokens=50,
    #         n=1,
    #         stop="."
    #     )
    description = response["choices"][0]["text"].strip()
    return description

# Load GPT-2 model for fallback
model_name = 'gpt2'
model = GPT2LMHeadModel.from_pretrained(model_name)
tokenizer = GPT2Tokenizer.from_pretrained(model_name)

def generate_description_hug(class_name):
    article = 'an' if class_name[0] in vowel_list else 'a'
    prompt = f"Describe what {article} {class_name} looks like visually in one line. Describe the detailed features to help in image classification."

    inputs = tokenizer.encode(prompt, return_tensors='pt')
    outputs = model.generate(inputs, max_length=150, num_return_sequences=1, no_repeat_ngram_size=2)
    description = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return description.split('classification', 1)[1].strip()

def load_class_names(words_file):
    class_dict = {}
    with open(words_file, 'r') as f:
        for line in f:
            parts = line.strip().split(' ', 1)
            if len(parts) == 2:
                wnid, name = parts
                class_dict[wnid] = name.split(',')[0].strip()
    return class_dict

WORDS_FILE = '/volumes2/datasets/LOC_synset_mapping.txt'
OUTPUT_FILE = '/volumes2/datasets/imagenet1k_description.json'

def main():
    class_dict = load_class_names(WORDS_FILE)
    # Generate descriptions for missing classes
    description_dict = {}
    for wnid, class_name in class_dict.items():
        description = generate_description_openai(class_name)
        description_dict[wnid] = description
    # Save to JSON
    output_file = '/volumes1/datasets/imagenet100_description.json'
    with open(output_file, 'w') as json_file:
        json.dump(description_dict, json_file, indent=4)

    print(f"Descriptions saved to {output_file}")


if __name__ == "__main__":
    main()
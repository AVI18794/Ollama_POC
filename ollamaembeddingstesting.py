import requests

# URL of the Ollama API endpoint for embeddings
url = "http://localhost:11434/api/embeddings"

# Text you want to embed
text_to_embed = "This is a sample text to generate embeddings."

# JSON data to send in the request
data = {
    "model": "nomic-embed-text:latest",  # or the model you have installed for embeddings
    "prompt": text_to_embed,  # Text to generate embeddings for
}

# Headers specifying content type
headers = {
    "Content-Type": "application/json"
}

# Sending POST request to the API
response = requests.post(url, json=data, headers=headers)

# Checking if the request was successful (status code 200)
if response.status_code == 200:
    print("Response from ollama: \n")
    value = response.json()
    print("The value type of response: ", type(value))
    print(value["embedding"])  # Print the generated embeddings
else:
    print(f"Error: {response.status_code} - {response.text}")
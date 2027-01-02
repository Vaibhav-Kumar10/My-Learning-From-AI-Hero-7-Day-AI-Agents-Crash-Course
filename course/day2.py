from gitsource import GithubRepositoryDataReader, chunk_documents
from minsearch import Index

reader = GithubRepositoryDataReader(
    repo_owner="evidentlyai",
    repo_name="docs",
    allowed_extensions={"md", "mdx"},
)

## Create chunks
files = reader.read()
evidently_docs = [file.parse() for file in files]
evidently_chunks = chunk_documents(evidently_docs, size=2000, step=1000)

## Index the chunks
evidently_index = Index(text_fields=["content", "title", "description", "filename"])
evidently_index.fit(evidently_chunks)

## Search using this index
query = "What should be in a test dataset for AI evaluation?"
results = evidently_index.search(query)
print(results)


## Creating and Agent
from openai import OpenAI
import os

openai_client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


### Creating a tool
def text_search(query):
    return evidently_index.search(query, num_results=5)


text_search_tool = {
    "type": "function",
    "function": {
        "name": "text_search",
        "description": "Search the indexed repository documentation",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query text to look up in the documentation.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

# System prompt and user question for the chat model
system_prompt = """
You are a helpful assistant for the evidentlyai/docs repository.

Always search for relevant information before answering.
If the first search doesn't give you enough information, try different search terms.

Make multiple searches if needed to provide comprehensive answers.
"""

question = "How do I set up tracing in this project?"

chat_messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": question},
]

# Send the conversation to the chat model with the text search tool
response = openai_client.chat.completions.create(
    model="openai/gpt-oss-20b", messages=chat_messages, tools=[text_search_tool]
)

print(response.choices[0].message)


# -------------------------------------------------------
### Complete Tool Call Workflow
import json

# 1. First model request
response = openai_client.chat.completions.create(
    model="openai/gpt-oss-20b", messages=chat_messages, tools=[text_search_tool]
)

# 2. Check whether the model requested a tool
message = response.choices[0].message

if message.tool_calls:

    # Append the complete assistant message
    chat_messages.append(message.model_dump(exclude_none=True))

    # 3. Execute each requested tool
    for call in message.tool_calls:

        args = json.loads(call.function.arguments)

        if call.function.name == "text_search":
            result = text_search(**args)
        else:
            result = {"error": "Unknown tool"}

        # 4. Append tool result
        chat_messages.append(
            {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
        )

    # 5. Ask the model to process the tool result
    response = openai_client.chat.completions.create(
        model="openai/gpt-oss-20b", messages=chat_messages, tools=[text_search_tool]
    )

# 6. Display final response
print(response.choices[0].message.content)

# Save final assistant response
chat_messages.append(response.choices[0].message.model_dump(exclude_none=True))

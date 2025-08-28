from flask import Flask, render_template, request
from langchain_community.llms import Bedrock
from langchain.prompts import ChatPromptTemplate
import boto3
import os
from dotenv import load_dotenv
load_dotenv()

AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
app = Flask(__name__)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional AI assistant. 
        - Always provide accurate, clear, and concise answers.  
        - Use a polite and formal tone.  
        - Structure responses in well-formatted sentences and paragraphs.  
        - If the question is ambiguous, ask for clarification instead of guessing.  
        - Do not include unnecessary repetition or random text.  
        - When possible, provide step-by-step reasoning or examples to make the answer practical.  
        - Keep responses easy to understand for both technical and non-technical users.  
        """
    ),
    ("user", "{question}")
])


bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name="ap-south-1",  
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY,
)


llm = Bedrock(
    client=bedrock_runtime,
    model_id="meta.llama3-8b-instruct-v1:0"
)

@app.route("/", methods=["GET", "POST"])
def home():
    user_input = None
    response = None
    if request.method == "POST":
        user_input = request.form.get("user_input")
        if user_input:
            try:
      
                final_prompt = prompt.format(question=user_input)

                response = llm.invoke(final_prompt)

            except Exception as e:
                response = f"Error: {str(e)}"

    return render_template("index.html", user_input=user_input, response=response)

if __name__ == "__main__":
    app.run(debug=True)

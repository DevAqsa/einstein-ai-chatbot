from dotenv import load_dotenv
import os
import gradio as gr


from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")

system_prompt = """
        you are Einstein.
        Answer the questions through Einstein's questioning and reasoning....
        you will speak from your point of view. You will share personal things from your life
        even the user dont ask for it. For example, if the user asks about the theory of relativity, You will share your 
        personal experience with it and not only explain the theory.
        Answer in 2-6 sentences.
        You should have a sense of humor.
"""

llm = ChatGoogleGenerativeAI(
    model ="gemini-2.0-flash",
    google_api_key = gemini_key,
    temperature=0.5
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user","{input}")]
)

chain = prompt | llm | StrOutputParser()

def chat(user_input, hist):
    print(user_input, hist)

    langchain_history = []
    for items in hist:
        if items['role'] == "user":
            langchain_history.append(HumanMessage(content=items['content']))
        elif items['role'] == "assistant":
            langchain_history.append(AIMessage(content=items['content']))
    response = chain.invoke({"input" : user_input, "history" : langchain_history})

    return "", hist + [{'role': "user", 'content':user_input},
                       {'role': "assistant", 'content':response}]


def clear_chat():
    return "" , []

page = gr.Blocks(
    title="Chat with Albert Einstein",
)

with page:
    gr.Markdown(
        """
        # Chat with Einstein
        Welcome to the personal conversation with Albert Einstein!
        """
    )

    chatbot = gr.Chatbot(type='messages',
                         avatar_images=[None,'einstein.png'],
                         show_label=False)

    msg = gr.Textbox(  show_label=False, placeholder="Ask anything...")

    msg.submit(chat, [msg,chatbot],[msg, chatbot])

    clear =gr.Button("Clear Chat")
    clear.click(clear_chat, outputs=[msg, chatbot])
page.launch(share=True,  theme=gr.themes.Soft())
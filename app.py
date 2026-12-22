# from flask import Flask, render_template, request
#
# from dotenv import load_dotenv
# import os
#
# #from langchain_community.embeddings import OpenAIEmbeddings
# from langchain_community.embeddings import OllamaEmbeddings
# from langchain_community.vectorstores import Chroma
#
# #from langchain_openai import ChatOpenAI
# from langchain_groq import ChatGroq
#
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
#
# load_dotenv()
#
# os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
#
# app = Flask(__name__)
#
# embedding_model = OllamaEmbeddings(
#     model='nomic-embed-text-v2-moe'
# )
#
# llm = ChatGroq(
#     model='openai/gpt-oss-120b'
# )
#
# prompt = ChatPromptTemplate.from_template(
# """
# You are a Hospital AI Assistant.
#
# Answer only from the context.
#
# <context>
# {context}
# </context>
#
# Question:
# {input}
# """
# )
#
# document_chain = create_stuff_documents_chain(
#     llm,
#     prompt
# )
#
# department_db = {
#
#     "Reception":
#         "01_reception.txt database",
#
#     "Billing":
#         "02_billing.txt database",
#
#     "Insurance":
#         "03_insurance.txt database",
#
#     "Cardiology":
#         "04_cardiology.txt database",
#
#     "Neurology":
#         "05_neurology_brain_tumor.txt database",
#
#     "Pharmacy":
#         "06_pharmacy.txt database",
#
#     "Emergency":
#         "07_emergency.txt database"
# }
#
#
# @app.route("/", methods=["GET", "POST"])
# def home():
#
#     answer = ""
#
#     if request.method == "POST":
#
#         department = request.form["department"]
#         question = request.form["question"]
#
#         vector_db = Chroma(
#             persist_directory=
#             "./Databases/" + department_db[department],
#
#             embedding_function=
#             embedding_model
#         )
#
#         docs = vector_db.similarity_search(
#             question,
#             k=3
#         )
#
#         result = document_chain.invoke(
#             {
#                 "input": question,
#                 "context": docs
#             }
#         )
#
#         answer = result
#
#     return render_template(
#         "index.html",
#         answer=answer
#     )
#
#
# if __name__ == "__main__":
#     app.run(debug=True)




from flask import Flask, render_template, request

from dotenv import load_dotenv

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()  # reads GROQ_API_KEY from .env

app = Flask(__name__)

embedding_model = OllamaEmbeddings(model="nomic-embed-text-v2-moe")
llm = ChatGroq(model="openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_template(
    """
You are the AI Assistant of ABC Hospital.

Answer only from the context. If the answer is not there, say you don't know.
Never share any individual patient's records or personal details.
Reply in short plain text without Markdown symbols or tables.

<context>
{context}
</context>

Question:
{input}
"""
)

document_chain = create_stuff_documents_chain(llm, prompt)

# Names must match what multilevel_databases.py creates (no space before "database")
department_db = {
    "Reception": "01_reception.txtdatabase",
    "Billing": "02_billing.txtdatabase",
    "Insurance": "03_insurance.txtdatabase",
    "Cardiology": "04_cardiology.txtdatabase",
    "Neurology": "05_neurology_brain_tumor.txtdatabase",
    "Pharmacy": "06_pharmacy.txtdatabase",
    "Emergency": "07_emergency.txtdatabase",
}


def rename_hospital(text):
    """The stored data still has the old name, so swap it before use."""
    for old, new in (
        ("Vihara Multispeciality Hospital", "ABC Hospital"),
        ("ViharaCare", "ABCCare"),
        ("viharahospital", "abchospital"),
        ("Vihara", "ABC"),
    ):
        text = text.replace(old, new)
    return text


@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    department = "Reception"
    question = ""

    if request.method == "POST":
        department = request.form.get("department", "Reception")
        question = request.form.get("question", "").strip()

        if department in department_db and question:
            try:
                vector_db = Chroma(
                    persist_directory="./Databases/" + department_db[department],
                    embedding_function=embedding_model,
                )
                docs = vector_db.similarity_search(question, k=3)
                for doc in docs:
                    doc.page_content = rename_hospital(doc.page_content)

                result = document_chain.invoke({"input": question, "context": docs})
                answer = rename_hospital(result)
            except Exception:
                app.logger.exception("Question failed")
                answer = "The assistant could not answer. Check that Ollama is running and your Groq key is set."

    return render_template(
        "index.html",
        answer=answer,
        department=department,
        question=question,
    )


if __name__ == "__main__":
    app.run(debug=True)

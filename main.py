import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components...")

# Must be the same embedding model used in ingestion.py, or the query vectors
# won't be comparable to the stored ones.
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

# Return the 3 chunks most similar to the question.
retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # this is a runnable

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """Join the retrieved chunks into one context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def retrieval_chain_without_lcel(query: str) -> str:
    """Naive RAG: run each step by hand, without LCEL."""
    # 1. Retrieve the chunks most relevant to the question.
    docs = retriever.invoke(query)

    # 2. Turn them into a single context string.
    context = format_docs(docs)

    # 3. Fill the prompt with the context and the question.
    messages = prompt_template.format_messages(context=context, question=query)

    # 4. Ask the LLM.
    response = llm.invoke(messages)

    return response.text


def create_retrieval_chain_with_lcel(): # no args, because this return a chain which is runnable so we will do .invoke() on this return value, so the input to the chain will be the input to the .invoke()
    """The same RAG flow, declared as an LCEL chain.

    Invoke it with {"question": "..."}. Because it's a Runnable, it also gets
    .stream(), .batch() and .ainvoke() for free.
    """
    retrieval_chain = (
        # Keep the input dict and add a "context" key to it:
        # take the question -> retrieve chunks -> join them into one string.
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        # {"question": ..., "context": ...} -> filled-in prompt messages
        | prompt_template
        # prompt messages -> AIMessage
        | llm
        # AIMessage -> plain string
        | StrOutputParser()
    )
    return retrieval_chain


if __name__ == "__main__":
    print("Retrieving...")

    query = "what is Pinecone in machine learning?"

    #print("\n" + "=" * 70)
    #print("IMPLEMENTATION 0: Raw LLM invocation (no RAG)")
    #print("=" * 70)
    #result_raw = llm.invoke([HumanMessage(content=query)])
    #print("\nAnswer:")
    #print(result_raw.text)

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: RAG without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: RAG with LCEL")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)


# packages imports
import os
from operator import itemgetter

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda

from langchain_ollama import OllamaEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import  ChatPromptTemplate
from langchain_core.messages import HumanMessage

load_dotenv()

print("Initializing components...")


# Step 1 --> Embedding model, LLM

local_ollama = OllamaEmbeddings(model='nomic-embed-text:latest')
groq_llm = ChatGroq(model='llama-3.3-70b-versatile')


# Step 2 --> Vectors stor Pinecone


vector_store = PineconeVectorStore(
    index_name=os.environ['INDEX_NAME_768'],
    embedding=local_ollama
)

# step 3 --> Retriever

retriever = vector_store.as_retriever(search_kwargs={'k':3})


# step 4 -> Prompt Template

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    
    Question: {question}
    
    Provide a detailed answer:
    """
)


# format docs

def format_docs(docs):
    return '\n\n'.join(doc.page_content for doc in docs)


# ============================================================================
# IMPLEMENTATION 1: Without LCEL (Simple Function-Based Approach)
# LCEL -> LangChain Expression Language
# ============================================================================

def retrieval_chain_without_lcel(user_query:str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
        - Manual step-by-step execution
        - No built-in streaming support
        - No async support without additional code
        - Harder to compose with other chains
        - More verbose and error-prone
    """


    # Step 1: Retrieve relevant documents

    docs = retriever.invoke(user_query)
    print('=' * 60)
    print('Retriever Documents:\n')
    for i,doc in enumerate(docs):
        print(f'Doc No: {i}\n')
        print(f'Doc Page Content:\n {doc.page_content}')
    print('=' * 60)

    # Step 2: Format documents into context string

    context = format_docs(docs)


    # Step 3: Format the prompt with context and question

    messages = prompt_template.format_messages(context=context,question=user_query)

    # Step 4: Invoke LLM with the formatted messages
    response = groq_llm.invoke(messages)

    # Step 5: Return the content
    return response.content


# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ============================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | groq_llm
        | StrOutputParser()
    )
    return retrieval_chain


# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - MY APPROACH
# ============================================================================
def create_retrieval_chain_with_lcel_my_approach():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (
            RunnableParallel({
                'context': retriever | RunnableLambda(format_docs),
                'question': RunnablePassthrough()
            })
        | prompt_template
        | groq_llm
        | StrOutputParser()
    )
    return retrieval_chain


if __name__ == '__main__':
    print("Retrieving...")

    # # Query
    query = "what is Pinecone in machine learning?"
    #
    # # ========================================================================
    # # Option 0: Raw invocation without RAG
    # # ========================================================================
    # print("\n" + "=" * 70)
    # print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    # print("=" * 70)
    # result_raw = groq_llm.invoke([HumanMessage(content=query)])
    # print("\nAnswer:")
    # print(result_raw.content)
    #
    # # ========================================================================
    # # Option 1: Use implementation WITHOUT LCEL
    # # ========================================================================
    # print("\n" + "=" * 70)
    # print("IMPLEMENTATION 1: Without LCEL")
    # print("=" * 70)
    # result_without_lcel = retrieval_chain_without_lcel(query)
    # print("\nAnswer:")
    # print(result_without_lcel)

    # ========================================================================
    # Option 2: Use implementation WITH LCEL (Better Approach)
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL - Better Approach")
    print("=" * 70)
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70)

    chain_with_lcel = create_retrieval_chain_with_lcel_my_approach()
    result_with_lcel = chain_with_lcel.invoke(query)
    print("\nAnswer:")
    print(result_with_lcel)
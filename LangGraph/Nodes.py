import os
from dotenv import load_dotenv
from BigProject.LangGraph.State import InputState, ragState
from BigProject.Models.Embedding.embedding_model import embed_model
from BigProject.Models.Re_ranker.re_ranker import re_ranker
from BigProject.DB_Qdrant.QdrantDB import Qdrant
from BigProject.WebSearch.ParamsWebSearch import params
from BigProject.Models.LLM.CEREBRAS.Cerebras import cerebras_client
from BigProject.Models.LLM.CEREBRAS.CerebrasPrompt import generation_prompt
from BigProject.Models.LLM.GEMINI.llm import gemini_client
from BigProject.Models.LLM.GEMINI.configContent import GenerateConfig
from serpapi import GoogleSearch
from duckduckgo_search import DDGS
from tavily import TavilyClient
from underthesea import sent_tokenize

load_dotenv()

""" User Input """
def UserInput(state: InputState):
    text_input = state.user_input
    query_vector = embed_model.encode(text_input).tolist()

    rs = {
        "user_input": text_input,
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode,
        "query_vector": query_vector
    }

    return rs

""" RetrieveDB """
def RetrieveDB(state: ragState):
    qdrant = Qdrant()
    query_vector = state.query_vector

    retrieve_points = qdrant.retrieve(query_vector= query_vector)

    datas = []
    for point in retrieve_points:
        datas.append(
            {
                "original_text": point.payload["original_text"],
                "source": point.payload["source"]
            }
        )

    rs = {
        "user_input": state.user_input,
        "query_vector": state.query_vector,
        "datas": datas,
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode,
    }

    return rs

""" ReRanking """
def ReRanking(state: ragState):
    original_texts = [text["original_text"] for text in state.datas]
    sources        = [text["source"] for text in state.datas]

    ranks = re_ranker.rank(
        query= state.user_input,
        documents= original_texts
    )

    rs = {
        "user_input": state.user_input,
        "datas": [
            {
                "original_text": original_texts[rank['corpus_id']],
                "source": sources[rank['corpus_id']],
                "score": rank["score"].item()
            } for rank in ranks
        ],
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode,
    }

    return rs

""" router """
def routing_function(state: ragState) -> str:
    higher_threshold = 0.7
    lower_threshold  = 0.3

    documents = state.datas
    numberOfdata = len(documents)
    incorrect_cnt= 0

    for document in documents:
        if document['score'] > higher_threshold:
            return "Correct"
        elif document['score'] < lower_threshold:
            incorrect_cnt += 1

    if incorrect_cnt == numberOfdata:
        return "Incorrect"
    else:
        return "Ambiguous"

""" Correct """
def Correct(state: ragState):
    higher_threshold = 0.7
    documents = state.datas
    correct_documents = []

    for document in documents:
        if document['score'] > higher_threshold:
            correct_documents.append(document)

    rs = {
        "user_input": state.user_input,
        "datas": correct_documents,
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode,
    }

    return rs

""" Ambiguous """
def Ambiguous(state: ragState):
    lower_threshold  = 0.3
    documents = state.datas
    ambiguous_documents = []

    for document in documents:
        if document['score'] >= lower_threshold:
            ambiguous_documents.append(document)

    rs = {
        "user_input": state.user_input,
        "datas": ambiguous_documents,
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode,
    }

    return rs

""" Incorrect """
def Incorrect(state: ragState):
    rs = {
        "user_input": state.user_input,
        "WebMode": state.WebMode
    }

    return rs

""" Knowledge Refinement """
def Refinement(state: ragState):
    documents = state.datas
    user_query = state.user_input

    final_text = ""

    for document in documents:
        original_text = document['original_text']
        source = document['source']

        segment_ori_text  = sent_tokenize(original_text)
        numberOfsplit     = len(segment_ori_text)

        if numberOfsplit%3 == 1:
            for segment_id in range(0, numberOfsplit, 3):
                if segment_id + 3 == numberOfsplit - 1:
                    text = " ".join(segment_ori_text[segment_id:])

                    score = re_ranker.rank(
                        query= user_query,
                        documents= [text]
                    )[0]['score']

                    if score >= 0.5:
                        final_text += f"Thông tin: {text}" + f"\n(Nguồn: {source}\n\n)"

                    break

                else:
                    text = " ".join(segment_ori_text[segment_id:segment_id+3])

                    score = re_ranker.rank(
                        query= user_query,
                        documents= [text]
                    )[0]['score']

                    if score >= 0.5:
                        final_text += f"Thông tin: {text}" + f"\n(Nguồn: {source}\n\n)"


        else:
            for segment_id in range(0, numberOfsplit, 3):
                text = " ".join(segment_ori_text[segment_id:segment_id+3])

                score = re_ranker.rank(
                    query= user_query,
                    documents= [text]
                )[0]['score']

                if score >= 0.5:
                    final_text += f"Thông tin: {text}" + f"\n(Nguồn: {source}\n\n)"

    rs = {
        "user_input": state.user_input,
        "input4LLM": final_text,
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode,
    }

    return rs

""" Search Web """
def SearchWeb(state: ragState):
    user_query = state.user_input
    webmode = state.WebMode

    if state.input4LLM is not None:
        existing_context = state.input4LLM
    else:
        existing_context = ""

    final_text = ""

    if webmode == 'Google':
        params['q'] = user_query
        results = GoogleSearch(params_dict= params)
        results = results.get_dict()

        if 'organic_results' in results:
            for result in results['organic_results']:
                keywords = ""

                if len(result['snippet_highlighted_words']) != 0:
                    keywords = ", ".join(result['snippet_highlighted_words'])

                final_text += (f"Đoạn trích: {result['snippet']}\n"
                               f"Từ khoá: {keywords}.\n"
                               f"Nguồn: {result['source']}.\n\n")

        else:
            final_text = 'Hệ thống không thể trích xuất thông tin câu hỏi từ các trang web.'


    elif webmode == 'DuckDuckGo':
        results = DDGS().text(keywords= user_query,
                              max_results= 3)

        if len(results) != 0:
            for result in results:
                final_text += (f"Nội dung: {result['body']}\n"
                               f"Tiêu đề: {result['title']}\n"
                               f"Nguồn: {result['href']}\n\n")

        else:
            final_text = 'Hệ thống không thể trích xuất thông tin câu hỏi từ các trang web.'


    else:
        tavily_client = TavilyClient(api_key= os.getenv("TAVILY_API"))
        results = tavily_client.search(
            query= user_query,
            max_results= 3,
            country= 'vietnam',
            search_depth= 'basic'
        )['results']

        if len(results) != 0:
            for result in results:
                final_text += (f"Nội dung: {result['content']}\n"
                               f"Tiêu đề: {result['title']}\n"
                               f"Nguồn: {result['url']}\n\n")

        else:
            final_text = 'Hệ thống không thể trích xuất thông tin câu hỏi từ các trang web.'

    final_text = existing_context + "\n\n=== Kết quả tìm kiếm trên web ===\n" + final_text

    rs = {
        "user_input": user_query,
        "LLMMode": state.LLMMode,
        "input4LLM": final_text
    }

    return rs

""" Generation """
def Generation(state: ragState):
    llm_mode = state.LLMMode
    user_input = state.user_input
    input4LLM = state.input4LLM

    system_prompt = generation_prompt.format(context_str=input4LLM)

    if llm_mode == 'Gemini':
        GenerateConfig.system_instruction = system_prompt
        result = gemini_client.models.generate_content(
            model= 'gemini-2.5-flash',
            contents= user_input,
            config= GenerateConfig
        ).text

    else:
        result = cerebras_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_input
                }
            ],
            model= llm_mode,
            n= 1,
            presence_penalty= 1.05,
            seed= 42,
            temperature= 0.5,
            top_p= 0.9
        ).choices[0].message.content

    rs = {
        "user_output": result,
        "WebMode": state.WebMode,
        "LLMMode": state.LLMMode
    }

    return rs
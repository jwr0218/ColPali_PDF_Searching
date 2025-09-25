from byaldi import RAGMultiModalModel
import base64
import os
import shutil
import gradio as gr 


RAG = RAGMultiModalModel.from_pretrained("vidore/colpali-v1.2", verbose=1)

def get_index(pdf,id):
    pdf_name = pdf.split('/')[-1]
    RAG.index(
        input_path=pdf,
        index_name=pdf_name,
        doc_ids=[id],
        store_collection_with_index=True, # set this to false if you don't want to store the base64 representation
        overwrite=True
    )

def search(query):
    results = RAG.search(query, k=3)
    # print(results)
    images = [base64.b64decode(res.base64) for res in results]
    return images

def reset_index(pdf):
    pdf_name = pdf.split('/')[-1]
    path = os.path.join('.byaldi/', pdf_name)
    if os.path.isdir(path):
        shutil.rmtree(path)
        print(f"Removed index at {path}")



with gr.Blocks() as demo:
    gr.Markdown("## PDF RAG Search with Gradio")
    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
        doc_id_input = gr.Number(label="Document ID", value=0, precision=0)
    with gr.Row():
        idx_btn = gr.Button("Index PDF")
        reset_btn = gr.Button("Reset Index")
    idx_output = gr.Textbox(label="Index Status")
    reset_output = gr.Textbox(label="Reset Status")

    with gr.Row():
        query_input = gr.Textbox(label="Search Query", placeholder="e.g. What is an LLM agent?")
        search_btn = gr.Button("Search")
    gallery = gr.Gallery(label="Search Results", columns=3, height="auto")

    idx_btn.click(fn=index_pdf, inputs=[pdf_input, doc_id_input], outputs=idx_output)
    reset_btn.click(fn=reset_index, inputs=pdf_input, outputs=reset_output)
    search_btn.click(fn=search_pdf, inputs=[query_input, pdf_input], outputs=gallery)





if __name__ =='__main__':
    pdf = "/workspace/colpali_RAG/data/AI_agent_개념.pdf"
    id = 0 
    get_index(pdf,id)
    query = "LLM agent란 무엇일까요?"
    images = search(query)
    reset_index(pdf)
    # print(images)

    id +=1
    pdf = "/workspace/colpali_RAG/data/제주항공.pdf"
    get_index(pdf,id)
    query = "핵심내용이 뭔가요?"
    images = search(query)
    # print(images)



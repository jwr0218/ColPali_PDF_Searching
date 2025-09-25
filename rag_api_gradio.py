
from byaldi import RAGMultiModalModel
import base64
import os
import shutil
import gradio as gr
from io import BytesIO
from PIL import Image as PILImage
# Load RAG model once
RAG = RAGMultiModalModel.from_pretrained("vidore/colpali-v1.2", verbose=1)
# Mapping from PDF filenames to document IDs
doc_map = {}
# Directory to store uploaded PDFs
UPLOAD_DIR = "./uploaded_pdfs"
index_text = ''
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Upload PDF and return server-side saved path
def upload_pdf(file_path: str) -> str:
    """
    Copy the PDF from given path to the server upload directory and return its saved path.
    """
    if not file_path or not os.path.isfile(file_path):
        raise gr.Error("No valid file uploaded")
    pdf_name = os.path.basename(file_path)
    save_path = os.path.join(UPLOAD_DIR, pdf_name)
    # Overwrite if exists
    shutil.copyfile(file_path, save_path)
    return save_path

# Index a PDF file and store its doc_id
def get_index(pdf_path: str) -> str:
    """
    Handle uploading and indexing of a PDF file, and record the mapping.
    """
    # 1) Upload to server
    save_path = upload_pdf(pdf_path)
    pdf_name = os.path.basename(save_path)
    if pdf_name in doc_map.keys():
        raise gr.Error('Same document name already get indexed. ')
    # 2) Remove existing index directory if present
    # idx_dir = os.path.join(RAG.index_root, pdf_name)
    # if os.path.isdir(idx_dir):
    #     shutil.rmtree(idx_dir)
    # 3) Assign a new doc_id
    doc_id = len(doc_map)
    # 4) Index the saved PDF under this doc_id
    # print('in index : ',pdf_name)
    RAG.index(
        input_path=save_path,
        index_name=pdf_name,
        doc_ids=[doc_id],
        store_collection_with_index=True,
        metadata= [{'doc_id' : doc_id}], 
        overwrite=True
    )
    # 5) Record mapping
    doc_map[doc_id] = pdf_name
    global index_text
    index_text += f"Indexed '{pdf_name}' with doc_id={doc_id}\n"
    return index_text



def search_pdf(query: str, pdf_index: str, k: int, search_all: bool):
    """
    Perform a search for the query. If search_all=False, restrict to the specified PDF.
    """
    global doc_map
    
    pdf_name = doc_map[pdf_index]
    # build search kwargs
    search_kwargs = {
        "query": query,
        "k": int(k),
        "return_base64_results": True,
    }
    if not search_all:
        # 인덱싱 시 metadata에 "doc_id": <int> 로 저장해두었다면,
        # 여기서 같은 키로 필터링
        search_kwargs["filter_metadata"] = {"doc_id": pdf_index}

    # 실제 검색 수행
    results = RAG.search(**search_kwargs)

    images = []
    for res in results:
        if res.base64:
            img_bytes = base64.b64decode(res.base64)
            img = PILImage.open(BytesIO(img_bytes))
            images.append(img)

    return images


# Reset all indices and clear mapping
def reset_all() -> str:
    """
    Remove all indices and uploaded PDFs from server, clear mapping, and reset in-memory RAG index.
    """
    global doc_map, RAG , index_text
    index_text = ''
    # Clear mapping
    doc_map.clear()
    # Remove uploaded files
    for fname in os.listdir(UPLOAD_DIR):
        os.remove(os.path.join(UPLOAD_DIR, fname))
    # Remove on-disk indices
    idx_root = './.byaldi'
    for entry in os.listdir(idx_root):
        full = os.path.join(idx_root, entry)
        if os.path.isdir(full):
            shutil.rmtree(full)
    # Reinitialize in-memory RAG model and index
    RAG = RAGMultiModalModel.from_pretrained("vidore/colpali-v1.2", verbose=1)
    return "All indices, uploaded files, and in-memory index have been reset."


# Build Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## PDF RAG Search with Gradio")
    # 🔥 작동 순서 안내 섹션 추가
    with gr.Row():
        with gr.Column():
            gr.Markdown("## 🚀 사용 방법 (How to Use)")
        with gr.Column():
            gr.Markdown("""
            ### 1️⃣ **PDF 업로드 및 인덱싱**
            - PDF 파일을 선택하고 "Upload & Index PDF" 버튼 클릭
            - 인덱싱 완료까지 잠시 기다려주세요
            
            ### 2️⃣ **검색 설정**
            - 검색하고 싶은 내용을 "Search Query"에 입력
            - 결과 개수(k) 설정 (기본값: 5)
            - 전체 문서 검색 or 특정 문서 검색 선택
            """)
        
        with gr.Column():

            gr.Markdown("""
            ### 3️⃣ **검색 실행**
            - "Search" 버튼을 클릭하여 검색 실행
            - 관련된 PDF 페이지들이 이미지로 표시됩니다
            
            ### 🔄 **초기화**
            - "Reset All Indices" 버튼으로 모든 데이터 초기화 가능
            """)
                    

            # gr.Markdown("""
            # ## ⚡ 주요 기능 (Key Features)
            
            # ✅ **멀티모달 검색**: 텍스트와 이미지를 모두 이해  
            # ✅ **빠른 인덱싱**: PDF를 빠르게 벡터화  
            # ✅ **정확한 매칭**: ColPali 모델 기반 고정밀 검색  
            # ✅ **시각적 결과**: 관련 페이지를 이미지로 제공  
            # ✅ **다중 문서**: 여러 PDF 동시 관리 가능  
            
            # ## 💡 팁 (Tips)
            # - 구체적인 질문일수록 더 정확한 결과
            # - 영어와 한국어 모두 지원
            # - 표, 그래프, 차트 내용도 검색 가능
            # - 검색 결과를 클릭하면 확대 가능
            # """)
    
    # 구분선 추가
    gr.Markdown("---")


    with gr.Row():

        with gr.Column():
            with gr.Column(scale=3, elem_id="pdf_upload_container"):
                # 파일 업로드 영역
                pdf_input = gr.File(
                    label="📁 Upload PDF", 
                    file_types=[".pdf"], 
                    type="filepath",
                    elem_id="pdf_file_input"
                )
                
                # 상태 표시 영역 (항상 동일한 높이 유지)
                gr.Markdown("💡 **지원 형식:** PDF 파일만 업로드 가능합니다.", elem_id="upload_info")
                
                # 버튼 영역 (고정 위치)
                with gr.Row(elem_id="upload_buttons"):
                    idx_btn = gr.Button("📤 Upload & Index PDF", variant="primary", size="lg")
                    reset_btn = gr.Button("🔄 Reset All Indices", variant="secondary")


        with gr.Column():
            query_input = gr.Textbox(label="Search Query", placeholder="e.g. What is an LLM agent?")
            k_input = gr.Number(value=5, label="Number of Results (k)")
            all_checkbox = gr.Checkbox(value=True, label="Search Across All Documents")
            target_id_input = gr.Number(value=0, label="Target Doc ID", interactive=False)

    demo.css = """
        #pdf_upload_container {
            min-height: 200px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }

        #pdf_file_input {
            flex-grow: 1;
            min-height: 100px;
        }

        #upload_info {
            height: 30px;
            margin: 10px 0;
        }

        #upload_buttons {
            margin-top: auto;
        }
        """

    # 여기까지 디자인 



    idx_status = gr.Textbox(label="Index Status")

        
    def toggle_target_id(search_all: bool):
        return gr.update(interactive=not search_all)
    all_checkbox.change(fn=toggle_target_id, inputs=[all_checkbox], outputs=[target_id_input])



    search_btn = gr.Button("Search")
    gallery = gr.Gallery(label="Search Results", columns=3, height="auto")

    # Event bindings
    idx_btn.click(fn=get_index, inputs=pdf_input, outputs=idx_status)
    reset_btn.click(fn=reset_all, outputs=idx_status)
    search_btn.click(
        fn=search_pdf,
        inputs=[query_input,  target_id_input, k_input, all_checkbox],
        outputs=gallery
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7866)

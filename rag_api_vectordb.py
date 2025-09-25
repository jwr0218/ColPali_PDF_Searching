from qdrant_client import QdrantClient, models
from colpali_engine.models import ColPali, ColPaliProcessor
import torch
import base64
import os
import shutil
import gradio as gr
from io import BytesIO
from PIL import Image as PILImage
import pdf2image
import numpy as np
from tqdm import tqdm

# Initialize Qdrant client (in-memory for development)
qdrant_client = QdrantClient(":memory:")

# Initialize ColPali model and processor
model_name = "vidore/colpali-v1.2"
colpali_model = ColPali.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0" if torch.cuda.is_available() else "cpu"
)
colpali_processor = ColPaliProcessor.from_pretrained(model_name)

# Collection configuration
collection_name = "pdf_collection"
vector_size = 128  # ColPali vector dimension

# Directory to store uploaded PDFs
UPLOAD_DIR = "./uploaded_pdfs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Global variables
doc_map = {}  # Maps doc_id to document info
index_text = ''
collection_created = False
global_point_id = 0  # Global counter for unique point IDs

def create_qdrant_collection():
    """Create Qdrant collection with multivector configuration"""
    global collection_created
    if collection_created:
        return
    
    try:
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                quantization_config=models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=True,
                    ),
                ),
            ),
        )
        collection_created = True
    except Exception as e:
        if "already exists" in str(e):
            collection_created = True
        else:
            raise e

def upload_pdf(file_path: str) -> str:
    """Copy the PDF from given path to the server upload directory and return its saved path."""
    if not file_path or not os.path.isfile(file_path):
        raise gr.Error("No valid file uploaded")
    
    pdf_name = os.path.basename(file_path)
    save_path = os.path.join(UPLOAD_DIR, pdf_name)
    shutil.copyfile(file_path, save_path)
    return save_path

def pdf_to_images(pdf_path: str):
    """Convert PDF pages to PIL Images"""
    try:
        images = pdf2image.convert_from_path(pdf_path, dpi=200)
        return images
    except Exception as e:
        raise gr.Error(f"Error converting PDF to images: {str(e)}")

def get_index(pdf_path: str) -> str:
    """Handle uploading and indexing of a PDF file"""
    global doc_map, index_text, global_point_id
    
    # Create collection if not exists
    create_qdrant_collection()
    
    # Upload PDF to server
    save_path = upload_pdf(pdf_path)
    pdf_name = os.path.basename(save_path)
    
    # Check if already indexed
    if pdf_name in [info['name'] for info in doc_map.values()]:
        raise gr.Error('Same document name already indexed.')
    
    try:
        # Convert PDF to images
        images = pdf_to_images(save_path)
        
        # Assign new doc_id
        doc_id = len(doc_map)
        
        # Process images in batches
        batch_size = 4  # Adjust based on GPU memory
        points = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch_images = images[i:i+batch_size]
                
                # Process images through ColPali
                processed_images = colpali_processor.process_images(batch_images).to(colpali_model.device)
                image_embeddings = colpali_model(**processed_images)
                
                # Create points for Qdrant
                for j, embedding in enumerate(image_embeddings):
                    multivector = embedding.cpu().float().numpy().tolist()
                    
                    # Convert image to base64 for storage
                    img_buffer = BytesIO()
                    batch_images[j].save(img_buffer, format='PNG')
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                    
                    points.append(
                        models.PointStruct(
                            id=global_point_id,  # Use integer ID
                            vector=multivector,
                            payload={
                                "doc_id": doc_id,
                                "page_num": i + j,
                                "pdf_name": pdf_name,
                                "image_base64": img_base64
                            }
                        )
                    )
                    global_point_id += 1
        
        # Upload points to Qdrant
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points
        )
        
        # Record mapping
        doc_map[doc_id] = {
            'name': pdf_name,
            'pages': len(images),
            'path': save_path
        }
        
        index_text += f"Indexed '{pdf_name}' with doc_id={doc_id}, {len(images)} pages\n"
        return index_text
        
    except Exception as e:
        raise gr.Error(f"Error during indexing: {str(e)}")

def search_pdf(query: str, pdf_index: int, k: int, search_all: bool):
    """Perform a search for the query"""
    if not query.strip():
        return []
    
    try:
        # Process query through ColPali
        with torch.no_grad():
            processed_query = colpali_processor.process_queries([query]).to(colpali_model.device)
            query_embedding = colpali_model(**processed_query)
            multivector_query = query_embedding[0].cpu().float().numpy().tolist()
        
        # Prepare search filter
        search_filter = None
        if not search_all and pdf_index in doc_map:
            search_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=pdf_index)
                    )
                ]
            )
        
        # Search in Qdrant
        search_result = qdrant_client.query_points(
            collection_name=collection_name,
            query=multivector_query,
            query_filter=search_filter,
            limit=int(k)
        )
        
        # Convert results to images
        images = []
        for point in search_result.points:
            if point.payload and "image_base64" in point.payload:
                img_base64 = point.payload["image_base64"]
                img_bytes = base64.b64decode(img_base64)
                img = PILImage.open(BytesIO(img_bytes))
                images.append(img)
        
        return images
        
    except Exception as e:
        raise gr.Error(f"Error during search: {str(e)}")

def reset_all() -> str:
    """Remove all indices and clear mapping"""
    global doc_map, index_text, collection_created, global_point_id
    
    try:
        # Delete collection
        if collection_created:
            qdrant_client.delete_collection(collection_name)
            collection_created = False
        
        # Clear mapping and text
        doc_map.clear()
        index_text = ''
        global_point_id = 0  # Reset point ID counter
        
        # Remove uploaded files
        for fname in os.listdir(UPLOAD_DIR):
            file_path = os.path.join(UPLOAD_DIR, fname)
            if os.path.isfile(file_path):
                os.remove(file_path)
        
        return "All indices, uploaded files, and collections have been reset."
        
    except Exception as e:
        return f"Error during reset: {str(e)}"

def get_doc_list():
    """Get list of indexed documents for dropdown"""
    if not doc_map:
        return gr.update(choices=[], value=0)
    
    choices = [(f"{info['name']} (ID: {doc_id})", doc_id) 
               for doc_id, info in doc_map.items()]
    return gr.update(choices=choices, value=list(doc_map.keys())[0] if doc_map else 0)

# Build Gradio interface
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
    gr.Markdown("---")

    with gr.Row():
        with gr.Column():
            # PDF Upload Section
            pdf_input = gr.File(
                label="📁 Upload PDF", 
                file_types=[".pdf"], 
                type="filepath"
            )
            
            with gr.Row():
                idx_btn = gr.Button("📤 Upload & Index PDF", variant="primary", size="lg")
                reset_btn = gr.Button("🔄 Reset All", variant="secondary")
            
            idx_status = gr.Textbox(label="Index Status", lines=5)

        with gr.Column():
            # Search Section
            query_input = gr.Textbox(
                label="Search Query", 
                placeholder="e.g. What is machine learning?"
            )
            
            with gr.Row():
                k_input = gr.Number(value=5, label="Results (k)", minimum=1, maximum=20)
                all_checkbox = gr.Checkbox(value=True, label="Search All Documents")
            
            target_id_input = gr.Dropdown(
                label="Target Document",
                choices=[],
                interactive=False
            )

    search_btn = gr.Button("🔍 Search", variant="primary", size="lg")
    gallery = gr.Gallery(
        label="Search Results", 
        columns=3, 
        height="auto",
        show_label=True
    )

    # Event handlers
    def toggle_target_selector(search_all: bool):
        return gr.update(interactive=not search_all)
    
    def update_doc_dropdown():
        return get_doc_list()
    
    # Event bindings
    idx_btn.click(
        fn=get_index, 
        inputs=pdf_input, 
        outputs=idx_status
    ).then(
        fn=update_doc_dropdown,
        outputs=target_id_input
    )
    
    reset_btn.click(
        fn=reset_all, 
        outputs=idx_status
    ).then(
        fn=update_doc_dropdown,
        outputs=target_id_input
    )
    
    all_checkbox.change(
        fn=toggle_target_selector, 
        inputs=[all_checkbox], 
        outputs=[target_id_input]
    )
    
    search_btn.click(
        fn=search_pdf,
        inputs=[query_input, target_id_input, k_input, all_checkbox],
        outputs=gallery
    )

if __name__ == "__main__":
    # Install required packages first:
    # pip install qdrant-client colpali-engine pdf2image torch gradio pillow
    demo.launch(server_name="0.0.0.0", server_port=7866)
from sentence_transformers import SentenceTransformer

def create_model(model_name,device):
    return SentenceTransformer(model_name,device=device)



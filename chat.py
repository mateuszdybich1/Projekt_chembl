from enum import Enum

import streamlit as st
from google import genai
from google.genai import types
from rdkit import Chem
from rdkit.Chem import Draw
import torch
from torch_geometric.data import Data, Batch
from ogb.utils import smiles2graph
from SimpleGine import SimpleGINE

MODEL_ARTIFACT_PATH = "models/gine_scaffold_mae.pt"


def smiles_to_graph_batch(smiles: str):
    graph_dict = smiles2graph(smiles)

    graph = Data(
        x=torch.tensor(graph_dict["node_feat"], dtype=torch.long),
        edge_index=torch.tensor(graph_dict["edge_index"], dtype=torch.long),
        edge_attr=torch.tensor(graph_dict["edge_feat"], dtype=torch.long),
    )

    return Batch.from_data_list([graph])

@st.cache_resource
def load_gnn_model():
    artifact = torch.load(MODEL_ARTIFACT_PATH, map_location="cpu")

    model = SimpleGINE(
        hidden_dim=artifact["hidden_dim"],
        dropout=artifact["dropout"],
    )
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()

    return model, artifact


def predict_pchembl(smiles: str) -> dict:
    """Predicts pChEMBL value for a molecule from SMILES."""
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        return {
            "smiles": smiles,
            "error": "Invalid SMILES. Could not draw molecule or predict pChEMBL.",
        }

    canonical_smiles = Chem.MolToSmiles(molecule)
    show_molecule(canonical_smiles)
    st.session_state.current_molecules.append(canonical_smiles)


    model, artifact = load_gnn_model()
    batch = smiles_to_graph_batch(canonical_smiles)

    with torch.no_grad():
        scaled_prediction = model(batch).item()

    predicted_pchembl = (
        scaled_prediction * artifact["target_std"] + artifact["target_mean"]
    )

    return {
        "smiles": canonical_smiles,
        "predicted_pchembl": round(predicted_pchembl, 3),
    }


MODEL_NAME = "gemini-3.1-flash-lite"
ROLE_KEY_STR = "role"
CONTENT_KEY_STR = "content"
MOLECULES_KEY_STR = "molecules"


class Role(str, Enum):
    USER = "user"
    MODEL = "model"


def draw_molecule(smiles: str):
    molecule = Chem.MolFromSmiles(smiles)
    return Draw.MolToImage(molecule, size=(350, 300))


def show_molecule(smiles: str):
    st.image(draw_molecule(smiles), caption=f"2D structure: {smiles}")


st.set_page_config(page_title="ChEMBL Chat")
st.title("ChEMBL Chat")

client = genai.Client(api_key="xxxx")

config = types.GenerateContentConfig(
    tools=[predict_pchembl]
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_molecules" not in st.session_state:
    st.session_state.current_molecules = []

for message in st.session_state.messages:
    role = Role(message[ROLE_KEY_STR])

    with st.chat_message(role.value):
        st.markdown(message[CONTENT_KEY_STR])

        for smiles in message.get(MOLECULES_KEY_STR, []):
            show_molecule(smiles)

if prompt := st.chat_input("Ask a question..."):
    st.session_state.current_molecules = []
    st.session_state.messages.append({ROLE_KEY_STR: Role.USER, CONTENT_KEY_STR: prompt})

    with st.chat_message(Role.USER.value):
        st.markdown(prompt)

    with st.chat_message(Role.MODEL.value):
        try:
            contents = []

            for message in st.session_state.messages:
                if message.get(CONTENT_KEY_STR):
                    role = Role(message[ROLE_KEY_STR])

                    contents.append(
                        types.Content(
                            role=role.value,
                            parts=[types.Part(text=message[CONTENT_KEY_STR])],
                        )
                    )

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )
            response_text = response.text or "Model did not return a text response."
            st.markdown(response_text)
        except Exception as exc:
            response_text = f"Could not get a response: {exc}"
            st.error(response_text)

        st.session_state.messages.append(
            {
                ROLE_KEY_STR: Role.MODEL,
                CONTENT_KEY_STR: response_text,
                MOLECULES_KEY_STR: st.session_state.current_molecules.copy(),
            }
        )

# Brain Tumor Detection

MSDS621 case study project, Regis University (December 2026)
Priyanka Saha, Jennifer Steiner

A U-Net model that finds tumor areas on brain MRI slices, and a web app that serves the model.
A user signs in, uploads an MRI image, and gets the image back with the tumor area marked by a red box.

## Model

- Data: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) from Kaggle, 3,929 MRI slices from 110 patients, each with a tumor mask
- Split: 3,005 train / 531 validation / 393 test (random split by image)
- Version 1: U-Net built from scratch in Keras
- Version 2: U-Net with a MobileNetV2 encoder pre-trained on ImageNet (the model used in the app)

| Model | Test Dice | Test IoU |
|---|---|---|
| Version 1, from scratch | 0.58 | 0.23 |
| Version 2, MobileNetV2 | 0.74 | 0.28 |

The model is trained in the notebook and saved as `unet_brain_mri.keras`.
The model file is not stored in Git. It is attached to a GitHub Release, and the pipeline downloads it.

## Repository

```
display.py               Streamlit web page (login, upload, result)
requirements.txt         packages for the web page
Dockerfile               image for the web page
api/main.py              FastAPI inference API (loads the model, returns the result)
api/requirements.txt     packages for the API
api/Dockerfile           image for the API
docker-compose.yml       runs Caddy, the page and the API together
Caddyfile                Caddy reverse proxy settings (HTTPS)
.github/workflows/       CI/CD pipeline (GitHub Actions)
*.ipynb                  training and testing notebooks
```

## How it works

```
Browser -> Caddy (HTTPS, port 443) -> Streamlit page -> Inference API -> U-Net model
```

- Caddy, the page and the API run as three Docker containers on one AWS EC2 server.
- Only Caddy is open to the internet. The page and the API talk over a private Docker network.
- Login, sign-up and approval use Amazon Cognito. Only users in the Cognito group `approved` can use the app.

The API resizes the image to 256 x 256, runs the model, and marks pixels with a score over 0.5 as tumor.
It returns whether a tumor was found, the share of the image marked as tumor, and the image with red boxes.

## Run locally

Put `unet_brain_mri.keras` in the `api` folder, then:

```
pip install -r api/requirements.txt
cd api
uvicorn main:app --port 8000
```

In a second terminal, from the main folder:

```
pip install -r requirements.txt
streamlit run display.py
```

The page needs a `.streamlit/secrets.toml` file with the Cognito settings:

```
[cognito]
region = "..."
client_id = "..."
client_secret = "..."
```

## Deploy

The pipeline in `.github/workflows/` is started from the Actions tab (Run workflow). It:

1. checks the Python code
2. downloads the model from the GitHub Release
3. builds the two Docker images and pushes them to GitHub Container Registry
4. connects to EC2 over SSH, writes the Cognito settings, pulls the images and restarts the containers with Docker Compose

GitHub secrets used: `EC2_HOST`, `EC2_SSH_KEY`, `COGNITO_POOL_ID`, `COGNITO_CLIENT_ID`, `COGNITO_CLIENT_SECRET`.

## Note

This is a student project. The results are not a medical diagnosis.

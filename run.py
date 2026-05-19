import sys
import os

# Añadir el directorio base al path para que las importaciones funcionen correctamente
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=5001)

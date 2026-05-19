from flask import Flask

def create_app():
    app = Flask(__name__, template_folder="../templates", static_folder="../static")
    
    # Registrar Blueprints
    from app.routes.agent_routes import agent_bp
    app.register_blueprint(agent_bp)
    
    return app

import os, tomllib, typing, langchain_core.messages, langchain_ollama, langchain_openai
from nicegui import ui

default_config = '''# About
version = "1.0.0"

# General
dark_mode = true
current_tab = 0

# Model info
provider = "ollama"
model = "qwen3:8b"
api_key = ""

# Workflow info
current_workflow_id = 0
workflow_names = ["Default workflow"]
workflow_ids = [0]'''

class exec_node(): 

    def __init__(self, name = 'John', desc = 'You are an executive.', model = ('ollama', 'no_key_provided'), up_nodes = [], down_nodes = [], llm = None): 
        self.name = name 
        self.desc = desc
        self.model = model
        self.up_nodes = up_nodes
        self.down_nodes = down_nodes
        self.llm = llm
        self.tools = 'exec'

class worker_node(): 

    def __init__(self, name = 'James', desc = 'You are a worker.', model = ('ollama', 'no_key_provided'), up_nodes = [], down_nodes = [], llm = None): 
        self.name = name 
        self.desc = desc
        self.model = model
        self.up_nodes = up_nodes
        self.down_nodes = down_nodes
        self.llm = llm
        self.tools = 'work'
    
class reporter_node(): 

    def __init__(self, name = 'Jim', desc = 'You are a reporter.', model = ('ollama', 'no_key_provided'), up_nodes = [], down_nodes = [], llm = None): 
        self.name = name 
        self.desc = desc
        self.model = model
        self.up_nodes = up_nodes
        self.down_nodes = down_nodes
        self.llm = llm
        self.tools = 'report'

if not os.path.exists('config.toml'): 
    with open('config.toml', 'w') as conf: 
        conf.write(default_config)
        config = tomllib.loads(default_config)
else: 
    with open('config.toml', 'rb') as conf: 
        config = tomllib.load(conf)
conf.close()

match config['model']: 
    case 'ollama': 
        llm = langchain_ollama.ChatOllama(config['model'])
    case 'openai': 
        llm = langchain_openai.ChatOpenAI(config['model'])

if config['dark_mode']: 
    colors = {'bg_main': '#0b1016', 
            'bg_card': '#161c24', 
            'bg_active': '#115e59', 
            'text_primary': '#f3f4f6', 
            'text_secondary': '#9ca3af', 
            'text_muted': '#6b7280', 
            'accent': '#2dd4bf'}
else: 
    colors = {'bg_main': '#0b1016', 
            'bg_card': '#161c24', 
            'bg_active': '#115e59', 
            'text_primary': '#f3f4f6', 
            'text_secondary': '#9ca3af', 
            'text_muted': '#6b7280', 
            'accent': '#2dd4bf'}

def nav_node(icon, label, active): 
    bg_class = f'bg-[{colors['bg_active']}]' if active else f'hover:bg-[{colors['bg_card']}]'
    text_class = f'text-[{colors['accent']}]' if active else f'text-[{colors['text_secondary']}]'
    icon_class = f'text-[{colors['accent']}]' if active else f'text-[{colors['text_secondary']}]'
    
    with ui.row().classes(f'w-full p-3 rounded-lg items-center justify-between cursor-pointer {bg_class} transition-colors'): 
        with ui.row().classes('items-center gap-4'): 
            ui.icon(icon).classes(f'text-xl {icon_class}')
            ui.label(label).classes(f'font-medium text-sm {text_class}')

def workflow_node(label, active): 
    text_class = f'text-white' if active else f'text-[{colors['text_secondary']}] hover:text-white'
    icon_class = f'bg-[{colors['accent']}]' if active else f'bg-[{colors['text_secondary']}]'

    with ui.row().classes('w-full items-center gap-5 group'): 
        ui.html(f'<div class="w-1.5 h-1.5 ml-2 rounded-full {icon_class}"></div>')
        ui.label(label).classes(f'font-medium text-sm {text_class} cursor-pointer transition-colors')

async def invoke_tools(model, message, tools) -> str: 

    response = llm.ainvoke(message)

    if not response.tool_calls: 
        return response.content

    for tool_call in response.tool_calls: 
        tool_result = await tools[tool_call['name']].ainvoke(tool_call['args'])

@ui.page('/main')
def main(): 

    ui.query('body').style(f'background-color: {colors["bg_main"]}; font-family: "Verdana", sans-serif; margin: 0; padding: 0; overflow: hidden;')
    ui.query('.nicegui-content').classes('p-0 m-0 w-full h-screen overflow-hidden')

    with ui.row().classes('w-full no-wrap overflow-hidden'): 

        with ui.column().classes(f'absolute w-[300px] h-screen p-4 bg-[{colors['bg_main']}] text-[{colors['text_primary']}] gap-6 border-r border-gray-800'): 

            with ui.row().classes('items-center gap-3 w-full'): 
                
                with ui.element('div').classes(f'flex items-center justify-center w-10 h-10 rounded-xl border-2 border-[{colors['accent']}] text-[{colors['accent']}]'): 
                    ui.icon('filter_center_focus').classes('text-2xl')
                ui.label('UPWELL').classes('text-2xl font-bold tracking-wide')
                ui.label('/ Ver 0.1.0').classes(f'text-sm text-[{colors['accent']}] font-mono mt-1')

                ui.label('BUILD / CONFIGURE').classes(f'text-[11px] font-bold text-[{colors['text_muted']}] tracking-widest mt-7 mb-1')
                nav_node('account_tree', 'Workspace', config['current_tab'] == 0)
                nav_node('memory', 'Model Selection', config['current_tab'] == 1)
                nav_node('electrical_services', 'Custom MCP', config['current_tab'] == 2)
                nav_node('storage', 'RAG Documents', config['current_tab'] == 3)

                with ui.row().classes('items-center justify-between mt-7 mb-1'): 
                    ui.label('WORKFLOWS').classes(f'text-[11px] font-bold mr-35 text-[{colors['text_muted']}] tracking-widest')
                    ui.icon('add').classes(f'text-[18px] font-bold text-[{colors['text_secondary']}] cursor-pointer hover:text-white')

                if config['current_tab'] == 0: 
                    for i in range(0, len(config['workflow_names'])): 
                        workflow_node(config['workflow_names'][i], i == config['workflow_ids'].index(config['current_workflow_id']))

            with ui.row().classes('absolute bottom-3 items-center gap-3 w-71'): 

                with ui.column().classes('w-full gap-1 mt-2 mr-4'):
                    with ui.row().classes(f'w-full items-center justify-between p-2 rounded-lg cursor-pointer hover:bg-[{colors['bg_card']}] text-[{colors['text_secondary']}] transition-colors'):
                        with ui.row().classes('items-center gap-3'):
                            ui.icon('dark_mode').classes('text-xl')
                            ui.label('Dark Mode').classes('text-sm font-medium')
                        ui.icon('unfold_more').classes(f'text-[{colors['text_muted']}] text-sm')
                    
                with ui.row().classes(f'w-full items-center bottom-0 justify-between p-2 mr-4 rounded-lg cursor-pointer hover:bg-[{colors['bg_card']}] text-[{colors['text_secondary']}] transition-colors'):
                    with ui.row().classes('items-center gap-3'):
                        ui.icon('help_outline').classes('text-xl')
                        ui.label('Docs & Support').classes('text-sm font-medium')
                    ui.icon('open_in_new').classes(f'text-[{colors['text_muted']}] text-sm')

        with ui.column().classes(f'w-full h-screen mt-6 ml-[300px] bg-[{colors['bg_main']}] text-[{colors['text_primary']}] gap-6'): 

            with ui.row().classes(f'w-full h-11 px-6 bg-[{colors['bg_main']}] border-b border-gray-800 items-center'):
                
                with ui.row().classes('items-center mb-3 gap-2 text-sm'):
                    ui.label('UPWELL').classes(f'text-[{colors['text_muted']}]')
                    ui.label('/').classes(f'text-[{colors['text_muted']}]')

                    match config['current_tab']: 
                        case 0: 
                            ui.label('Workspace').classes(f'text-white font-medium')
                        case 1: 
                            ui.label('Model Selection').classes(f'text-white font-medium')
                        case 2: 
                            ui.label('Custom MCP').classes(f'text-white font-medium')
                        case 3: 
                            ui.label('RAG Documents').classes(f'text-white font-medium')

                with ui.column().classes('w-full mx-auto p-5 gap-6'): 
        
                    with ui.row().classes('w-full justify-between items-end'): 

                        with ui.column().classes('gap-1'): 
                            ui.label('Orchestration Workspace').classes('text-3xl font-bold text-white')
                            ui.label('Build the structure and execute your trading strategy here.').classes(f'text-sm text-[{colors['text_secondary']}]')
                        
                        with ui.row().classes('gap-3'): 
                            
                            with ui.button('Share', icon = 'share').props('flat').classes(f'bg-[{colors['bg_card']}] text-white border border-gray-800 rounded-md text-sm px-4'):
                                pass

                            with ui.button('Run workflow', icon = 'play_arrow').classes(f'bg-[{colors['accent']}] text-black font-semibold rounded-md text-sm px-4'): 
                                pass

                    with ui.row().classes(f'w-full justify-between items-center border-b border-gray-800 pb-2 mt-2'): 

                        with ui.row().classes('gap-6 items-center'): 
                            with ui.row().classes('items-center gap-2 cursor-pointer text-white'): 
                                ui.icon('hub').classes('text-lg')
                                ui.label('Canvas').classes('font-medium text-sm')
                            ui.label('Run history').classes(f'text-sm text-[{colors['text_muted']}] cursor-pointer hover:text-white')
                        
                        with ui.row().classes('items-center gap-4 text-sm'):

                            ui.label('x nodes / x layers').classes(f'text-[{colors['text_muted']}] text-xs') # add node logic

                            with ui.button('Add node', icon = 'add').props('flat').classes(f'text-white border border-[{colors['accent']}] rounded-lg px-3 py-1 text-xs'):
                                pass

                            with ui.button('Add layer', icon = 'add').props('flat').classes(f'text-white border border-[{colors['accent']}] rounded-lg px-3 py-1 text-xs'):
                                pass

ui.run(main)
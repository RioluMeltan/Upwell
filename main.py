import os, tomllib
from nicegui import ui

default_config = '''# About
version = "1.0.0"

# General
dark_mode = true
current_tab = 0

# Workflow info
current_workflow_id = 0
workflow_count = 1

# Workflows
workflow_names = ["Default workflow"]
workflow_ids = [0]'''

if not os.path.exists('config.toml'): 
    with open('config.toml', 'w') as conf: 
        conf.write(default_config)
        config = tomllib.loads(default_config)
else: 
    with open('config.toml', 'rb') as conf: 
        config = tomllib.load(conf)
conf.close()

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

def nav_node(icon, label, active = False): 
    bg_class = f'bg-[{colors['bg_active']}]' if active else f'hover:bg-[{colors['bg_card']}]'
    text_class = 'text-teal-300' if active else f'text-[{colors['text_secondary']}]'
    icon_class = 'text-teal-400' if active else f'text-[{colors['text_secondary']}]'
    
    with ui.row().classes(f'w-full p-3 rounded-lg items-center justify-between cursor-pointer {bg_class} transition-colors'):
        with ui.row().classes('items-center gap-4'):
            ui.icon(icon).classes(f'text-xl {icon_class}')
            ui.label(label).classes(f'font-medium text-sm {text_class}')

def workflow_node(label, selected): 
    with ui.row().classes('w-full items-center gap-5 py-2 cursor-pointer group'):
        if selected: 
            with ui.element('div').classes(f'flex items-center w-50 h-10 rounded-xl border-2 border-[{colors['text_muted']}]'): 
                ui.html(f'<div class="w-1.5 h-1.5 ml-2 mr-4 rounded-full bg-[{colors['accent']}]"></div>')
                ui.label(label).classes(f'text-sm text-[{colors['text_secondary']}] group-hover:text-white transition-colors')
        else: 
            ui.html(f'<div class="w-1.5 h-1.5 rounded-full bg-[{colors['accent']}]"></div>')
            ui.label(label).classes(f'text-sm text-[{colors['text_secondary']}] group-hover:text-white transition-colors')

@ui.page('/main')
def main(): 

    ui.query('body').style(f'background-color: {colors['bg_main']}; font-family: "Inter", sans-serif;')

    with ui.column().classes(f'w-[300px] h-screen p-2 bg-[{colors['bg_main']}] text-[{colors['text_primary']}] gap-6 border-r border-gray-800'): 

        with ui.row().classes('items-center gap-3 w-full'): 
            
            with ui.element('div').classes(f'flex items-center justify-center w-10 h-10 rounded-xl border-2 border-[{colors['accent']}] text-[{colors['accent']}]'): 
                ui.icon('filter_center_focus').classes('text-2xl')
            ui.label('UPWELL').classes('text-2xl font-bold tracking-wide')
            ui.label('/ Ver 0.1.0').classes(f'text-sm text-[{colors['text_muted']}] font-mono mt-1')

            ui.label('BUILD / CONFIGURE').classes(f'text-[11px] font-bold text-[{colors['text_muted']}] tracking-widest mt-7 mb-1')
            nav_node('account_tree', 'Workspace')
            nav_node('memory', 'AI Model Selection')
            nav_node('electrical_services', 'Custom Tools')
            nav_node('storage', 'RAG Documents')

            with ui.row().classes('items-center gap-25 justify-between mt-7 mb-1'): 
                ui.label('RECENT WORKFLOWS').classes(f'text-[11px] font-bold text-[{colors['text_muted']}] tracking-widest')
                ui.icon('add').classes(f'text-[18px] font-bold text-[{colors['text_secondary']}] cursor-pointer hover:text-white')

            for i in range(0, config['workflow_count']): 
                workflow_node(config['workflow_names'][i], i == config['workflow_ids'].index(config['current_workflow_id']))
ui.run(main)
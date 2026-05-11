import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Send, Bot, User, Settings, Database, Code, RefreshCw, Cpu, Layers } from 'lucide-react';
import { cn } from './lib/utils';
import { motion, AnimatePresence } from 'motion/react';

interface Message {
  role: 'user' | 'model';
  content: string;
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([
    { role: 'model', content: "System initialized. NeuroLite AI is online and ready for inference." }
  ]);
  const [input, setInput] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [temperature, setTemperature] = useState(0.7);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isGenerating) return;

    const userMsg: Message = { role: 'user', content: input };
    const newMessages = [...messages, userMsg];
    setMessages(newMessages);
    setInput('');
    setIsGenerating(true);

    try {
      // Add a temporary model message that we will stream into
      setMessages((prev) => [...prev, { role: 'model', content: '' }]);

      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: newMessages, temperature })
      });

      if (!response.body) throw new Error("No response body");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let done = false;

      while (!done) {
        const { value, done: doneReading } = await reader.read();
        done = doneReading;
        if (value) {
          const chunk = decoder.decode(value, { stream: true });
          const lines = chunk.split('\n');
          
          for (const line of lines) {
            if (line.startsWith('data: ')) {
              const dataStr = line.slice(6);
              if (dataStr === '[DONE]') {
                done = true;
                break;
              }
              try {
                const data = JSON.parse(dataStr);
                if (data.error) {
                  console.error("Server error:", data.error);
                  break;
                }
                setMessages((prev) => {
                  const updated = [...prev];
                  const lastMsg = updated[updated.length - 1];
                  lastMsg.content += data.text;
                  return updated;
                });
              } catch (err) {
                // Ignore parse errors from partial chunks
              }
            }
          }
        }
      }
    } catch (error) {
      console.error("Generation error:", error);
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="flex h-screen bg-neutral-900 text-neutral-100 font-sans selection:bg-teal-500/30">
      
      {/* Sidebar - Represents the technical details / architecture menu */}
      <aside className="w-72 bg-neutral-950 border-r border-neutral-800 flex flex-col">
        <div className="p-4 border-b border-neutral-800 flex items-center gap-3">
          <div className="bg-teal-500/10 p-2 rounded-lg text-teal-400">
            <Cpu size={24} />
          </div>
          <div>
            <h1 className="font-semibold text-lg leading-tight tracking-tight">NeuroLite AI</h1>
            <p className="text-xs text-neutral-500 font-mono">v0.1.0-alpha • local</p>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-6">
          
          <div className="space-y-2">
            <h2 className="text-xs font-bold text-neutral-500 uppercase tracking-wider mb-3">Model Engine</h2>
            
            <div className="bg-neutral-900 rounded-lg p-3 text-sm border border-neutral-800">
              <div className="flex justify-between items-center mb-2">
                <span className="text-neutral-400">Status</span>
                <span className="flex items-center text-teal-400 text-xs px-2 py-0.5 bg-teal-400/10 rounded-full">
                  <span className="w-1.5 h-1.5 bg-teal-400 rounded-full mr-1.5 animate-pulse" />
                  Online
                </span>
              </div>
              <div className="flex justify-between items-center mb-2">
                <span className="text-neutral-400">Context Size</span>
                <span className="font-mono text-neutral-300">4096 tokens</span>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-neutral-400">Device</span>
                <span className="font-mono text-neutral-300">CUDA:0</span>
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <h2 className="text-xs font-bold text-neutral-500 uppercase tracking-wider mb-3">Generation Params</h2>
            <div className="px-1 text-sm">
              <div className="flex justify-between mb-2">
                <label className="text-neutral-400">Temperature</label>
                <span className="font-mono text-neutral-300">{temperature}</span>
              </div>
              <input 
                type="range" 
                min="0" max="2" step="0.1" 
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
                className="w-full accent-teal-500 bg-neutral-800 rounded-lg appearance-none h-1.5"
              />
            </div>
          </div>

          <nav className="space-y-1">
             <h2 className="text-xs font-bold text-neutral-500 uppercase tracking-wider mb-3">Architecture</h2>
             <a href="#" className="flex items-center gap-3 px-3 py-2 text-sm text-neutral-400 hover:text-neutral-100 hover:bg-neutral-900 rounded-md transition-colors">
               <Layers size={16} /> Transformer Block
             </a>
             <a href="#" className="flex items-center gap-3 px-3 py-2 text-sm text-neutral-400 hover:text-neutral-100 hover:bg-neutral-900 rounded-md transition-colors">
               <Code size={16} /> Own Tokenizer (BPE)
             </a>
             <a href="#" className="flex items-center gap-3 px-3 py-2 text-sm text-neutral-400 hover:text-neutral-100 hover:bg-neutral-900 rounded-md transition-colors">
               <Database size={16} /> PostgreSQL + Redis
             </a>
          </nav>

        </div>
        <div className="p-4 border-t border-neutral-800 text-xs text-neutral-600 text-center">
          NeuroLite Engine v1.0<br/>PyTorch & TS Architecture
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="flex-1 flex flex-col bg-neutral-900 relative">
        {/* Header */}
        <header className="h-14 border-b border-neutral-800 flex items-center justify-between px-6 bg-neutral-900/80 backdrop-blur-sm z-10">
           <h2 className="font-medium text-neutral-200">Terminal Interface</h2>
           <button 
             onClick={() => setMessages([{ role: 'model', content: "System initialized. NeuroLite AI is online and ready for inference." }])}
             className="text-neutral-400 hover:text-neutral-100 p-2 rounded-md hover:bg-neutral-800 transition-colors"
           >
             <RefreshCw size={18} />
           </button>
        </header>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-4 md:p-8 scroll-smooth">
          <div className="max-w-3xl mx-auto space-y-6">
            <AnimatePresence initial={false}>
              {messages.map((msg, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.3 }}
                  className={cn(
                    "flex gap-4",
                    msg.role === 'user' ? "flex-row-reverse" : "flex-row"
                  )}
                >
                  <div className={cn(
                    "flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center",
                    msg.role === 'user' ? "bg-indigo-500/20 text-indigo-400" : "bg-teal-500/20 text-teal-400"
                  )}>
                    {msg.role === 'user' ? <User size={18} /> : <Bot size={18} />}
                  </div>
                  
                  <div className={cn(
                    "max-w-[85%] px-4 py-3 rounded-2xl",
                    msg.role === 'user' 
                      ? "bg-indigo-500 text-white rounded-tr-none" 
                      : "bg-neutral-800 text-neutral-200 rounded-tl-none border border-neutral-700/50"
                  )}>
                    {msg.role === 'user' ? (
                       <div className="whitespace-pre-wrap">{msg.content}</div>
                    ) : (
                      <div className="markdown-body prose prose-invert prose-p:leading-relaxed prose-pre:bg-neutral-900 prose-pre:border prose-pre:border-neutral-800 max-w-none text-sm space-y-2">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {msg.content || (isGenerating && i === messages.length - 1 ? '...' : '')}
                        </ReactMarkdown>
                      </div>
                    )}
                  </div>
                </motion.div>
              ))}
            </AnimatePresence>
            <div ref={messagesEndRef} className="h-4" />
          </div>
        </div>

        {/* Input Area */}
        <div className="p-4 bg-gradient-to-t from-neutral-900 via-neutral-900 to-transparent">
          <div className="max-w-3xl mx-auto">
            <form 
              onSubmit={handleSubmit}
              className="relative flex items-center bg-neutral-800 rounded-2xl border border-neutral-700 shadow-xl focus-within:ring-2 focus-within:ring-teal-500/50 focus-within:border-teal-500/50 transition-all"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Message NeuroLite..."
                disabled={isGenerating}
                className="w-full bg-transparent text-neutral-100 py-4 pl-5 pr-14 outline-none placeholder:text-neutral-500 disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!input.trim() || isGenerating}
                className="absolute right-3 p-2 bg-teal-500 hover:bg-teal-400 disabled:bg-neutral-700 text-neutral-950 disabled:text-neutral-500 rounded-xl transition-colors shrink-0"
              >
                <Send size={18} className={cn(isGenerating && "opacity-50")} />
              </button>
            </form>
            <div className="text-center mt-3 text-[11px] text-neutral-500">
              NeuroLite AI inference engine operates locally on restricted context windows. Model weights are experimental.
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

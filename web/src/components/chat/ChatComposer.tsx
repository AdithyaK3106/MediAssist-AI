'use client';

import React, { useState, useRef, useEffect } from 'react';
import {
  Smile,
  Plus,
  Mic,
  Send,
  FileText,
  Image as ImageIcon,
  Activity,
  Camera,
  X
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { Message } from '@/types/chat';

interface ChatComposerProps {
  placeholder: string;
  quickPrompts: string[];
  draftValue: string;
  onDraftChange: (text: string) => void;
  onSendMessage: (text: string) => void;
  onUploadFile?: (file: File) => void;
  quotedMessage?: Message | null;
  onCancelQuote?: () => void;
  accentColor?: string;
  language?: 'en' | 'hi';
}

export const ChatComposer: React.FC<ChatComposerProps> = ({
  placeholder,
  quickPrompts,
  draftValue,
  onDraftChange,
  onSendMessage,
  onUploadFile,
  quotedMessage,
  onCancelQuote,
  accentColor = '#00a884',
  language = 'en'
}) => {
  const [showAttachments, setShowAttachments] = useState(false);
  const [showQuickPrompts, setShowQuickPrompts] = useState(true);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const hindiQuickPrompts = [
    'सीने में तेज दर्द (इमरजेंसी चेक)',
    '2 दिन से तेज बुखार और बदन दर्द',
    'रक्तचाप (BP) और दिल की धड़कन जांच',
    'खून की जांच (CBC रिपोर्ट) दिखाएं'
  ];

  const activeQuickPrompts = language === 'hi' ? hindiQuickPrompts : quickPrompts;
  const activePlaceholder =
    language === 'hi' ? 'अपने स्वास्थ्य लक्षण या प्रश्न हिन्दी में दर्ज करें...' : placeholder;

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      const scrollH = textareaRef.current.scrollHeight;
      textareaRef.current.style.height = `${Math.min(Math.max(scrollH, 42), 130)}px`;
    }
  }, [draftValue]);

  const handleSend = () => {
    if (!draftValue || !draftValue.trim()) return;
    onSendMessage(draftValue.trim());
    onDraftChange('');
    if (textareaRef.current) {
      textareaRef.current.style.height = '42px';
      textareaRef.current.focus();
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleFilePicked = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      if (onUploadFile) {
        onUploadFile(file);
      } else {
        onSendMessage(`Attached: [${file.name}]`);
      }
      setShowAttachments(false);
      // Reset input value so same file can be uploaded again if needed
      e.target.value = '';
    }
  };

  const hasText = draftValue.trim().length > 0;

  const attachmentOptions = [
    {
      id: 'pdf',
      label: 'Upload Lab Report PDF',
      icon: <FileText size={18} className="text-[#3b82f6]" />,
      action: () => {
        if (fileInputRef.current) {
          fileInputRef.current.accept = '.pdf,application/pdf';
          fileInputRef.current.click();
        }
      }
    },
    {
      id: 'image',
      label: 'Medical Image / Skin Photo',
      icon: <ImageIcon size={18} className="text-[#ec4899]" />,
      action: () => {
        if (fileInputRef.current) {
          fileInputRef.current.accept = 'image/png,image/jpeg,image/webp,image/jpg';
          fileInputRef.current.click();
        }
      }
    },
    {
      id: 'vitals',
      label: 'Log Vitals (BP / Pulse)',
      icon: <Activity size={18} className="text-[#ef4444]" />,
      action: () => {
        onDraftChange('BP: 126/82 mmHg, Resting Pulse: 74 bpm');
        setShowAttachments(false);
        textareaRef.current?.focus();
      }
    },
    {
      id: 'camera',
      label: 'Capture Camera / Scan',
      icon: <Camera size={18} className="text-[#10b981]" />,
      action: () => {
        if (fileInputRef.current) {
          fileInputRef.current.accept = 'image/*';
          fileInputRef.current.click();
        }
      }
    }
  ];

  return (
    <div
      className="relative w-full border-t flex flex-col z-20 select-none theme-surface"
      style={{
        backgroundColor: 'var(--bg-panel-header)',
        borderColor: 'var(--border-subtle)'
      }}
    >
      {/* Hidden File Picker */}
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFilePicked}
        className="hidden"
      />

      {/* Quick Prompts Bar (Above Composer) */}
      {showQuickPrompts && activeQuickPrompts.length > 0 && !hasText && (
        <div className="px-4 pt-2 pb-1 flex items-center gap-1.5 overflow-x-auto no-scrollbar">
          <span className="text-[11px] font-medium text-[var(--text-muted)] shrink-0 mr-1">
            {language === 'hi' ? 'सुझाव:' : 'Suggestions:'}
          </span>
          {activeQuickPrompts.map((prompt, i) => (
            <motion.button
              key={i}
              whileTap={{ scale: 0.95 }}
              onClick={() => {
                onDraftChange(prompt);
                textareaRef.current?.focus();
              }}
              className="text-[12px] font-medium px-2.5 py-0.5 rounded-full border shrink-0 transition-colors hover:border-[#00a884] hover:text-[#00a884]"
              style={{
                backgroundColor: 'var(--bg-sidebar)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)'
              }}
            >
              {prompt}
            </motion.button>
          ))}
        </div>
      )}

      {/* Quoted Message Preview Bar */}
      <AnimatePresence>
        {quotedMessage && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            className="px-4 py-2 flex items-center justify-between border-b"
            style={{
              backgroundColor: 'var(--bubble-quoted)',
              borderLeft: `4px solid ${accentColor}`,
              borderColor: 'var(--border-subtle)'
            }}
          >
            <div className="flex-1 min-w-0 pr-2">
              <span className="text-[11px] font-bold text-[#00a884] block">
                Replying to {quotedMessage.sender === 'user' ? 'yourself' : 'Specialist'}
              </span>
              <p className="text-[12.5px] text-[var(--text-secondary)] truncate">
                {quotedMessage.text}
              </p>
            </div>
            <button
              onClick={onCancelQuote}
              className="p-1 rounded-full text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X size={16} />
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Floating Attachment Speed-Dial Menu */}
      <AnimatePresence>
        {showAttachments && (
          <motion.div
            initial={{ opacity: 0, y: 16, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 16, scale: 0.95 }}
            transition={{ duration: 0.16 }}
            className="absolute left-4 bottom-[72px] w-64 rounded-xl shadow-xl border p-2 flex flex-col gap-1 z-30 select-none"
            style={{
              backgroundColor: 'var(--bg-panel-header)',
              borderColor: 'var(--border-subtle)'
            }}
          >
            <div className="text-[11px] font-bold text-[var(--text-muted)] px-2.5 py-1 uppercase tracking-wider">
              Clinical Attachments
            </div>
            {attachmentOptions.map((opt) => (
              <button
                key={opt.id}
                onClick={opt.action}
                className="w-full px-2.5 py-2 rounded-lg flex items-center gap-3 text-left text-[13px] font-medium text-[var(--text-primary)] hover:bg-[rgba(134,150,160,0.14)] transition-colors"
              >
                <div className="w-8 h-8 rounded-full bg-[rgba(134,150,160,0.12)] flex items-center justify-center shrink-0">
                  {opt.icon}
                </div>
                <span>{opt.label}</span>
              </button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Composer Controls Bar */}
      <div className="min-h-[58px] px-3 py-1.5 flex items-end gap-2">
        {/* Left Action Buttons: Smile & Plus */}
        <div className="h-[42px] flex items-center gap-1 text-[var(--icon-default)]">
          <button
            title="Emoji & Symptoms"
            onClick={() => onDraftChange(draftValue + ' 🩺')}
            className="w-10 h-10 rounded-full flex items-center justify-center hover:bg-[rgba(134,150,160,0.12)] transition-colors"
          >
            <Smile size={23} />
          </button>

          <motion.button
            title="Attach Medical Document / Vitals"
            onClick={() => setShowAttachments(!showAttachments)}
            animate={{ rotate: showAttachments ? 45 : 0 }}
            transition={{ duration: 0.2 }}
            className="w-10 h-10 rounded-full flex items-center justify-center hover:bg-[rgba(134,150,160,0.12)] transition-colors"
          >
            <Plus size={24} />
          </motion.button>
        </div>

        {/* Center: Expandable Message Input */}
        <div
          className="flex-1 min-h-[42px] py-1 px-3.5 rounded-lg border transition-colors flex items-center"
          style={{
            backgroundColor: 'var(--bg-input)',
            borderColor: 'var(--border-subtle)'
          }}
        >
          <textarea
            ref={textareaRef}
            rows={1}
            value={draftValue}
            onChange={(e) => onDraftChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={activePlaceholder}
            className="w-full resize-none bg-transparent outline-none text-[15px] leading-[20px] text-[var(--text-primary)] placeholder-[var(--text-placeholder)] overflow-y-auto no-scrollbar max-h-[130px]"
          />
        </div>

        {/* Right Action: Voice Note or Send Button */}
        <div className="h-[42px] flex items-center">
          {hasText ? (
            <motion.button
              initial={{ scale: 0.6, rotate: -20 }}
              animate={{ scale: 1, rotate: 0 }}
              exit={{ scale: 0.6 }}
              whileTap={{ scale: 0.9 }}
              onClick={handleSend}
              title="Send Message"
              className="w-10 h-10 rounded-full flex items-center justify-center text-white shadow-md transition-transform"
              style={{ backgroundColor: '#00a884' }}
            >
              <Send size={18} className="translate-x-0.5" />
            </motion.button>
          ) : (
            <button
              title={language === 'hi' ? 'बोलकर लक्षण दर्ज करें' : 'Voice Input (Clinical Dictation)'}
              onClick={() =>
                onDraftChange(
                  language === 'hi'
                    ? 'रोगी को 2 दिनों से तेज बुखार और लगातार सिरदर्द की शिकायत है।'
                    : 'Patient reports persistent dull headache for 2 days.'
                )
              }
              className="w-10 h-10 rounded-full flex items-center justify-center text-[var(--icon-default)] hover:bg-[rgba(134,150,160,0.12)] transition-colors"
            >
              <Mic size={22} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

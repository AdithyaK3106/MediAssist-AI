'use client';

import React, { useRef, useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronDown, Shield, Lock } from 'lucide-react';
import { SpecialistChannel, Message, ChannelId } from '@/types/chat';
import { BangaloreZone } from '@/data/bangaloreZones';
import { ChatHeader } from './ChatHeader';
import { MessageBubble } from './MessageBubble';
import { ChatComposer } from './ChatComposer';
import { TailIn } from '@/components/icons/WhatsAppIcons';

interface ChatStageProps {
  channel: SpecialistChannel;
  draftText: string;
  onDraftChange: (text: string) => void;
  onSendMessage: (text: string) => void;
  onUploadFile?: (file: File) => void;
  onSwitchSpecialist: (targetId: ChannelId, presetText?: string) => void;
  onToggleDrawer: () => void;
  onClearChat: () => void;
  currentZone?: BangaloreZone;
  onSelectZone?: (zone: BangaloreZone) => void;
  language?: 'en' | 'hi';
  onToggleLanguage?: (lang: 'en' | 'hi') => void;
}

export const ChatStage: React.FC<ChatStageProps> = ({
  channel,
  draftText,
  onDraftChange,
  onSendMessage,
  onUploadFile,
  onSwitchSpecialist,
  onToggleDrawer,
  onClearChat,
  currentZone,
  onSelectZone,
  language = 'en',
  onToggleLanguage
}) => {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [unreadScrolledCount, setUnreadScrolledCount] = useState(0);
  const [quotedMessage, setQuotedMessage] = useState<Message | null>(null);

  // Preserve scroll history independently per channel
  const scrollPositionsRef = useRef<Record<string, number>>({});
  const activeChannelIdRef = useRef<string>(channel.id);

  // Auto-scroll to bottom
  const scrollToBottom = (behavior: ScrollBehavior = 'smooth') => {
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTo({
        top: scrollContainerRef.current.scrollHeight,
        behavior
      });
      setShowScrollBottom(false);
      setUnreadScrolledCount(0);
    }
  };

  // Scroll listener for floating scroll-to-bottom button & recording per-channel scroll position
  const handleScroll = () => {
    if (!scrollContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = scrollContainerRef.current;
    scrollPositionsRef.current[activeChannelIdRef.current] = scrollTop;

    const distanceFromBottom = scrollHeight - scrollTop - clientHeight;
    if (distanceFromBottom > 180) {
      setShowScrollBottom(true);
    } else {
      setShowScrollBottom(false);
      setUnreadScrolledCount(0);
    }
  };

  // Restore scroll position when switching channels
  useEffect(() => {
    activeChannelIdRef.current = channel.id;
    const savedPosition = scrollPositionsRef.current[channel.id];

    const applyScroll = () => {
      if (!scrollContainerRef.current) return;
      if (typeof savedPosition === 'number') {
        scrollContainerRef.current.scrollTop = savedPosition;
      } else {
        scrollContainerRef.current.scrollTop = scrollContainerRef.current.scrollHeight;
      }
    };

    applyScroll();
    const frameId = requestAnimationFrame(applyScroll);
    return () => cancelAnimationFrame(frameId);
  }, [channel.id]);

  const lastMessage = channel.messages[channel.messages.length - 1];
  const lastMessageContent = lastMessage?.text || '';

  useEffect(() => {
    if (!scrollContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = scrollContainerRef.current;
    const isNearBottom = scrollHeight - scrollTop - clientHeight < 200;

    if (isNearBottom) {
      scrollToBottom('smooth');
    } else {
      setUnreadScrolledCount((prev) => prev + 1);
    }
  }, [channel.messages.length, channel.isTyping, lastMessageContent]);

  const handleSend = (text: string) => {
    onSendMessage(text);
    setQuotedMessage(null);
  };

  return (
    <main className="flex-1 min-w-[500px] h-full flex flex-col relative z-10 overflow-hidden theme-surface">
      {/* Top Channel Header (59px) */}
      <ChatHeader
        channel={channel}
        currentZone={currentZone}
        onSelectZone={onSelectZone}
        language={language}
        onToggleLanguage={onToggleLanguage}
        onToggleDrawer={onToggleDrawer}
        onClearChat={onClearChat}
        onExportChat={() => {
          const transcript = channel.messages
            .map((m) => `[${m.timestamp}] ${m.sender.toUpperCase()}: ${m.text}`)
            .join('\n\n');
          const blob = new Blob([transcript], { type: 'text/plain' });
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = `${channel.id}_consultation_transcript.txt`;
          a.click();
        }}
      />

      {/* Message Stream with Authentic WhatsApp Doodle Wallpaper Pattern */}
      <div
        ref={scrollContainerRef}
        onScroll={handleScroll}
        className="wa-chat-pattern flex-1 overflow-y-auto overflow-x-hidden relative px-4 sm:px-[6%] md:px-[8%] lg:px-[10%] py-4"
      >
        {/* Animated Message Stream Container (160ms easeOut Cross-Fade on Channel Switch) */}
        <motion.div
          key={channel.id}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.16, ease: 'easeOut' }}
          className="relative z-10 flex flex-col min-h-full justify-start pb-4"
        >
          {/* Top Clinical Notice Banner */}
          <div
            className="max-w-[520px] mx-auto mb-4 px-3 py-2 rounded-lg text-center text-[12.5px] leading-snug flex items-center justify-center gap-2 select-none shadow-xs"
            style={{
              backgroundColor: 'var(--bubble-Notice)',
              color: 'var(--text-secondary)'
            }}
          >
            <Lock size={13} className="shrink-0 text-amber-600 dark:text-amber-400" />
            <span>
              {language === 'hi'
                ? 'इस चैनल में संदेश क्लिनिकल AI सहायक द्वारा संसाधित किए जाते हैं। आपातकाल में तुरंत 112 / 108 पर संपर्क करें।'
                : 'Messages in this channel are processed by a clinical AI assistant. For acute medical emergencies, contact local emergency services (112 / 911) immediately.'}
            </span>
          </div>

          {/* Sticky Date Divider Pill */}
          <div className="sticky top-2 z-20 flex justify-center mb-3 select-none">
            <span
              className="text-[12.5px] font-medium px-3 py-1 rounded-[7.5px] shadow-xs backdrop-blur-sm"
              style={{
                backgroundColor: 'var(--bubble-system)',
                color: 'var(--text-secondary)',
                boxShadow: '0 1px 0.5px rgba(11,20,26,0.13)'
              }}
            >
              {language === 'hi' ? 'आज (TODAY)' : 'TODAY'}
            </span>
          </div>

          {/* Render All Messages in Channel */}
          {channel.messages.map((message, index) => {
            const prevMessage = index > 0 ? channel.messages[index - 1] : null;
            const isFirstInGroup =
              !prevMessage || prevMessage.sender !== message.sender;

            return (
              <MessageBubble
                key={message.id}
                message={message}
                isFirstInGroup={isFirstInGroup}
                onSwitchSpecialist={onSwitchSpecialist}
                onQuickReplyClick={(reply) => handleSend(reply)}
                onQuoteReply={(msg) => setQuotedMessage(msg)}
              />
            );
          })}

          {/* Bot Typing Indicator Bubble (3 Pulse Dots) */}
          {channel.isTyping && (
            <motion.div
              initial={{ opacity: 0, scale: 0.9, y: 6 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.9 }}
              className="relative mt-2.5 flex items-start"
            >
              <div
                className="relative px-4 py-3 rounded-[7.5px] rounded-tl-none shadow-sm flex items-center gap-1.5"
                style={{
                  backgroundColor: 'var(--bubble-incoming)',
                  boxShadow: '0 1px 0.5px rgba(11,20,26,0.13)'
                }}
              >
                <TailIn className="text-[var(--bubble-incoming)]" />
                <span className="w-2 h-2 rounded-full bg-[var(--text-muted)] typing-dot" />
                <span className="w-2 h-2 rounded-full bg-[var(--text-muted)] typing-dot" />
                <span className="w-2 h-2 rounded-full bg-[var(--text-muted)] typing-dot" />
              </div>
            </motion.div>
          )}
        </motion.div>
      </div>

      {/* Floating Scroll-to-Bottom Button */}
      <AnimatePresence>
        {showScrollBottom && (
          <motion.button
            initial={{ opacity: 0, scale: 0.75, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.75, y: 12 }}
            transition={{ type: 'spring', stiffness: 420, damping: 28 }}
            onClick={() => scrollToBottom('smooth')}
            className="absolute bottom-[78px] right-6 w-[42px] h-[42px] rounded-full flex items-center justify-center shadow-lg z-20 transition-colors border"
            style={{
              backgroundColor: 'var(--bg-panel-header)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--icon-default)'
            }}
          >
            <ChevronDown size={20} />
            {unreadScrolledCount > 0 && (
              <span className="absolute -top-1 -right-1 min-w-[18px] h-[18px] rounded-full bg-[#00a884] text-white text-[10px] font-bold flex items-center justify-center px-1">
                {unreadScrolledCount}
              </span>
            )}
          </motion.button>
        )}
      </AnimatePresence>

      {/* Bottom Composer Bar */}
      <ChatComposer
        placeholder={channel.composerPlaceholder}
        quickPrompts={channel.quickPrompts}
        draftValue={draftText}
        onDraftChange={onDraftChange}
        onSendMessage={handleSend}
        onUploadFile={onUploadFile}
        quotedMessage={quotedMessage}
        onCancelQuote={() => setQuotedMessage(null)}
        accentColor={channel.avatarColor}
        language={language}
      />
    </main>
  );
};

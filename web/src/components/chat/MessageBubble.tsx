'use client';

import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  ChevronDown,
  Copy,
  CornerUpLeft,
  Check,
  Building2,
  Phone,
  BookOpen,
  MapPin,
  ShieldCheck,
  AlertTriangle,
  PhoneCall
} from 'lucide-react';
import { Message, ChannelId } from '@/types/chat';
import { TailIn, TailOut, DoubleTick } from '@/components/icons/WhatsAppIcons';
import { SpecialistReferralCard } from './SpecialistReferralCard';

interface MessageBubbleProps {
  message: Message;
  isFirstInGroup: boolean;
  onSwitchSpecialist: (targetId: ChannelId, presetText?: string) => void;
  onQuickReplyClick?: (text: string) => void;
  onQuoteReply?: (message: Message) => void;
}

function isHindiText(text: string): boolean {
  return /[\u0900-\u097F]/.test(text || '');
}

function renderFormattedContent(rawText: string) {
  if (!rawText) return null;

  // 1. Strip decorative emojis to ensure clean clinical typography
  const clean = rawText
    .replace(/[\u{1F300}-\u{1FAFF}\u{2300}-\u{23FF}\u{2600}-\u{27BF}\u{FE00}-\u{FE0F}\u{1F1E0}-\u{1F1FF}]/gu, '')
    // Also remove redundant nearest hospital text block if it exists in older messages
    .replace(/(?:Nearest Hospitals \(Bangalore\):|निकटतम अनुशंसित अस्पताल)[\s\S]*?(?=(?:Medical Disclaimer:|चिकित्सा अस्वीकरण:|$))/i, '');

  const lines = clean.split('\n');

  return (
    <div className="space-y-1">
      {lines.map((line, lineIdx) => {
        const trimmed = line.trim();
        if (!trimmed) {
          return <div key={lineIdx} className="h-1.5" />;
        }

        // Section header recognition
        const bare = trimmed.replace(/^[\s*#\-•]+/, '').replace(/[\s*:]+$/, '');
        const isMainTitle =
          bare === 'Clinical Triage Assessment' ||
          bare === 'प्रारंभिक स्वास्थ्य विश्लेषण' ||
          bare === 'Emergency Medical Assessment' ||
          bare === 'आपातकालीन चिकित्सा मूल्यांकन' ||
          bare === 'Emergency Veto Override' ||
          bare === 'Critical Medical Emergency' ||
          bare === 'गंभीर चिकित्सीय आपातकाल' ||
          bare === 'आपातकालीन सुरक्षा चेतावनी';

        const isEmergencyTitle =
          bare.toLowerCase().includes('emergency') ||
          bare.includes('आपातकाल') ||
          bare.toLowerCase().includes('veto override');

        const isStandaloneHeader = /^(?:Suspected Conditions|Top Possible Conditions|Possible Conditions|Clinical Rationale|Urgency Level|Recommended Action|Supportive Self-Care Guidelines|Red-Flag Warning Signs|When to Seek Immediate Care|Caution|Medical Disclaimer|Nearest Hospitals|Emergency Contacts|Immediate Emergency Instructions|संभावित स्थितियां|चिकित्सीय कारण|आवश्यकता स्तर|सलाह|सहायक घरेलू देखभाल|डॉक्टर को कब तुरंत दिखाएं|चिकित्सा अस्वीकरण|आपातकालीन संपर्क|तत्काल आपातकालीन निर्देश|आपातकालीन सुरक्षा निर्देश)$/i.test(bare);

        if (isMainTitle) {
          return (
            <div
              key={lineIdx}
              className={`font-bold text-[14.5px] pb-1 border-b ${
                isEmergencyTitle
                  ? 'text-red-600 dark:text-red-400 border-red-300 dark:border-red-800'
                  : 'text-[#00a884] border-[var(--border-subtle)]'
              }`}
            >
              {bare}
            </div>
          );
        }

        if (isStandaloneHeader) {
          return (
            <div
              key={lineIdx}
              className={`font-semibold text-[13.5px] mt-2 pt-0.5 ${
                bare.toLowerCase().includes('emergency') || bare.includes('आपातकाल')
                  ? 'text-red-600 dark:text-red-400'
                  : 'text-[var(--text-primary)]'
              }`}
            >
              {bare}:
            </div>
          );
        }

        // Parse inline **bold** or *bold* cleanly without raw asterisks
        const parts = line.split(/(\*\*.*?\*\*|\*.*?\*)/g);

        return (
          <div key={lineIdx} className="text-[14px] leading-[19px] text-[var(--text-primary)]">
            {parts.map((part, pIdx) => {
              if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
                return (
                  <strong key={pIdx} className="font-semibold text-[var(--text-primary)]">
                    {part.slice(2, -2)}
                  </strong>
                );
              }
              if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
                return (
                  <strong key={pIdx} className="font-semibold text-[var(--text-primary)]">
                    {part.slice(1, -1)}
                  </strong>
                );
              }
              return part;
            })}
          </div>
        );
      })}
    </div>
  );
}

export const MessageBubble: React.FC<MessageBubbleProps> = ({
  message,
  isFirstInGroup,
  onSwitchSpecialist,
  onQuickReplyClick,
  onQuoteReply
}) => {
  const [isHovered, setIsHovered] = useState(false);
  const [showMenu, setShowMenu] = useState(false);
  const [copied, setCopied] = useState(false);

  const isUser = message.sender === 'user';
  const isEmergency = Boolean(message.clinicalAlert || message.is_emergency);
  const isHindi = isHindiText(message.text) || message.language === 'hi';

  const handleCopy = () => {
    navigator.clipboard.writeText(message.text);
    setCopied(true);
    setTimeout(() => {
      setCopied(false);
      setShowMenu(false);
    }, 1200);
  };

  return (
    <div
      className={`relative w-full flex flex-col ${
        isUser ? 'items-end' : 'items-start'
      } ${isFirstInGroup ? 'mt-2.5' : 'mt-0.5'}`}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => {
        setIsHovered(false);
        setShowMenu(false);
      }}
    >
      <motion.div
        initial={
          isUser
            ? { opacity: 0, scale: 0.92, x: 12, y: 8 }
            : { opacity: 0, scale: 0.92, x: -12, y: 8 }
        }
        animate={{ opacity: 1, scale: 1, x: 0, y: 0 }}
        transition={{ type: 'spring', stiffness: 500, damping: 32 }}
        className={`relative max-w-[88%] md:max-w-[75%] lg:max-w-[65%] px-2.5 pt-1.5 pb-2 text-[14.2px] leading-[19px] select-text break-words shadow-sm transition-colors ${
          isEmergency
            ? 'border-2 border-red-500/80 shadow-red-500/10 '
            : ''
        }${
          isUser
            ? `bg-[var(--bubble-outgoing)] text-[var(--text-primary)] ${
                isFirstInGroup ? 'rounded-[7.5px] rounded-tr-none' : 'rounded-[7.5px]'
              }`
            : `bg-[var(--bubble-incoming)] text-[var(--text-primary)] ${
                isFirstInGroup ? 'rounded-[7.5px] rounded-tl-none' : 'rounded-[7.5px]'
              }`
        }`}
        style={{
          boxShadow: '0 1px 0.5px rgba(11,20,26,0.13)'
        }}
      >
        {/* Authentic WhatsApp Tail SVGs */}
        {isFirstInGroup && (
          isUser ? (
            <TailOut className="text-[var(--bubble-outgoing)]" />
          ) : (
            <TailIn className="text-[var(--bubble-incoming)]" />
          )
        )}

        {/* Hover Dropdown Chevron Trigger */}
        <div className="absolute top-1 right-1 z-10">
          <AnimatePresence>
            {(isHovered || showMenu) && (
              <motion.button
                initial={{ opacity: 0, y: -3 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -3 }}
                transition={{ duration: 0.12 }}
                onClick={(e) => {
                  e.stopPropagation();
                  setShowMenu(!showMenu);
                }}
                className="w-5 h-5 rounded-full flex items-center justify-center bg-[rgba(0,0,0,0.06)] dark:bg-[rgba(255,255,255,0.08)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              >
                <ChevronDown size={14} />
              </motion.button>
            )}
          </AnimatePresence>

          {/* Context Menu */}
          <AnimatePresence>
            {showMenu && (
              <motion.div
                initial={{ opacity: 0, scale: 0.85 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.85 }}
                transition={{ duration: 0.14 }}
                className="absolute right-0 top-6 w-44 rounded-lg shadow-lg border py-1.5 z-30 select-none"
                style={{
                  backgroundColor: 'var(--bg-panel-header)',
                  borderColor: 'var(--border-subtle)'
                }}
              >
                <button
                  onClick={() => {
                    onQuoteReply?.(message);
                    setShowMenu(false);
                  }}
                  className="w-full px-3 py-1.5 text-left text-[13px] flex items-center gap-2 text-[var(--text-primary)] hover:bg-[rgba(134,150,160,0.14)]"
                >
                  <CornerUpLeft size={14} />
                  <span>Reply</span>
                </button>
                <button
                  onClick={handleCopy}
                  className="w-full px-3 py-1.5 text-left text-[13px] flex items-center gap-2 text-[var(--text-primary)] hover:bg-[rgba(134,150,160,0.14)]"
                >
                  {copied ? <Check size={14} className="text-[#00a884]" /> : <Copy size={14} />}
                  <span>{copied ? 'Copied' : 'Copy Message'}</span>
                </button>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Quoted Message Reference */}
        {message.quotedMessage && (
          <div
            className="mb-1.5 p-2 rounded border-l-4 text-[12.5px] leading-tight select-none"
            style={{
              backgroundColor: 'var(--bubble-quoted)',
              borderColor: '#00a884'
            }}
          >
            <span className="font-semibold text-[#00a884] block mb-0.5">
              {message.quotedMessage.sender === 'user' ? 'You' : 'Specialist AI'}
            </span>
            <p className="text-[var(--text-secondary)] truncate">
              {message.quotedMessage.text}
            </p>
          </div>
        )}

        {/* Critical Emergency Action Banner */}
        {isEmergency && (
          <div className="mb-2.5 p-3 rounded-lg border-2 border-red-500 bg-red-50 dark:bg-red-950/60 text-red-900 dark:text-red-100 select-none shadow-sm">
            <div className="flex items-center gap-2 mb-1.5 font-bold text-[13.5px] uppercase tracking-wide text-red-600 dark:text-red-400">
              <AlertTriangle size={18} className="shrink-0 text-red-600 dark:text-red-400 animate-pulse" />
              <span>
                {isHindi
                  ? 'गंभीर चिकित्सीय आपातकाल — तुरंत सहायता लें'
                  : 'Critical Medical Emergency — Immediate Care Required'}
              </span>
            </div>
            <p className="text-[12px] text-red-700 dark:text-red-300 mb-2.5 leading-snug">
              {isHindi
                ? 'लक्षणों के आधार पर तत्काल अस्पताल आपातकालीन विभाग (ER) की आवश्यकता है। कृपया तुरंत 112 या 108 पर संपर्क करें।'
                : 'Immediate emergency room (ER) resuscitation is required based on reported acute symptoms. Do not delay care.'}
            </p>
            <div className="flex flex-wrap gap-2">
              <a
                href="tel:112"
                className="flex-1 min-w-[130px] flex items-center justify-center gap-1.5 py-2 px-3 rounded-md bg-red-600 hover:bg-red-700 text-white font-bold text-[12.5px] shadow-sm transition-transform active:scale-95 no-underline"
              >
                <PhoneCall size={14} />
                <span>{isHindi ? '112 आपातकालीन कॉल' : 'Call 112 (National)'}</span>
              </a>
              <a
                href="tel:108"
                className="flex-1 min-w-[130px] flex items-center justify-center gap-1.5 py-2 px-3 rounded-md bg-amber-600 hover:bg-amber-700 text-white font-bold text-[12.5px] shadow-sm transition-transform active:scale-95 no-underline"
              >
                <PhoneCall size={14} />
                <span>{isHindi ? '108 एम्बुलेंस' : 'Call 108 (Ambulance)'}</span>
              </a>
            </div>
          </div>
        )}

        {/* Message Content with Clean Typography & Markdown Support (No raw ** or emojis) */}
        <div className="pr-4 select-text">
          {renderFormattedContent(message.text)}
          {message.isStreaming && (
            <span className="inline-block w-1.5 h-3.5 ml-1 bg-[#00a884] animate-pulse align-middle rounded-xs" />
          )}
        </div>

        {/* Interactive Structured Diagnostic Vitals Summary Cards (Deferred until streaming finishes) */}
        {!message.isStreaming && message.vitalsSummary && message.vitalsSummary.length > 0 && (
          <div
            className="mt-2.5 p-2.5 rounded-lg border-l-[3px] border-[#00a884] space-y-2 select-none shadow-xs"
            style={{ backgroundColor: 'var(--bubble-quoted)' }}
          >
            <div className="text-[11.5px] font-bold text-[#00a884] uppercase tracking-wider flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <ShieldCheck size={13} />
                Clinical Reference Intervals
              </span>
              <span className="text-[10px] text-[var(--text-muted)] font-normal">
                Physiological Normal
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[12.5px]">
              {message.vitalsSummary.map((item, idx) => (
                <div
                  key={idx}
                  className="flex flex-col p-2 rounded bg-[rgba(0,0,0,0.03)] dark:bg-[rgba(255,255,255,0.04)] border border-transparent hover:border-[rgba(0,168,132,0.3)] transition-colors"
                >
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-secondary)] font-medium text-[12px]">
                      {item.label}:
                    </span>
                    <span
                      className={`font-semibold text-[12.5px] px-1.5 py-0.5 rounded text-xs ${
                        item.status === 'warning'
                          ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400 font-bold'
                          : item.status === 'alert'
                          ? 'bg-red-500/15 text-red-600 dark:text-red-400 font-bold'
                          : 'bg-emerald-500/10 text-[#00a884]'
                      }`}
                    >
                      {item.value}
                    </span>
                  </div>

                  {item.clinical_note && (
                    <p className="text-[11px] text-[var(--text-muted)] mt-1 leading-tight">
                      {item.clinical_note}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Recommended Bangalore Hospitals Card (Deferred until streaming finishes) */}
        {!message.isStreaming && message.recommendedHospitals && message.recommendedHospitals.length > 0 && (
          <div
            className="mt-2.5 p-2.5 rounded-lg border select-none shadow-xs"
            style={{
              backgroundColor: 'var(--bubble-quoted)',
              borderColor: 'var(--border-subtle)'
            }}
          >
            <div className="text-[11.5px] font-bold text-[var(--text-primary)] uppercase tracking-wider mb-2 flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[#00a884]">
                <Building2 size={13} />
                Nearest Bangalore Healthcare Facilities
              </span>
              <span className="text-[10px] text-[var(--text-muted)]">
                Haversine Proximity
              </span>
            </div>

            <div className="space-y-1.5">
              {message.recommendedHospitals.slice(0, 3).map((hosp, idx) => (
                <div
                  key={idx}
                  className="p-2 rounded bg-[rgba(0,0,0,0.03)] dark:bg-[rgba(255,255,255,0.04)] flex flex-col gap-1 text-[12px]"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[var(--text-primary)] truncate max-w-[70%]">
                      {idx + 1}. {hosp.name}
                    </span>
                    <span className="px-1.5 py-0.5 rounded text-[11px] font-medium bg-[#00a884]/15 text-[#00a884] shrink-0">
                      {hosp.distance} km
                    </span>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                    <span className="flex items-center gap-1">
                      <MapPin size={11} />
                      {hosp.zone}
                    </span>
                    <a
                      href={`tel:${hosp.phone}`}
                      className="flex items-center gap-1 text-[#3b82f6] hover:underline"
                    >
                      <Phone size={10} />
                      {hosp.phone}
                    </a>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Formula Academic Citation Banner (Deferred until streaming finishes) */}
        {!message.isStreaming && message.formulaCitation && (
          <div className="mt-2 pt-1 border-t text-[11px] text-[var(--text-muted)] flex items-center gap-1 select-none">
            <BookOpen size={11} className="text-[#00a884] shrink-0" />
            <span className="truncate italic">Citation: {message.formulaCitation}</span>
          </div>
        )}

        {/* Specialist Referral Contact Card if present (Deferred until streaming finishes) */}
        {!message.isStreaming && message.referralCard && (
          <SpecialistReferralCard
            card={message.referralCard}
            onSwitchSpecialist={onSwitchSpecialist}
          />
        )}

        {/* Timestamp & Read Receipt */}
        <div className="float-right ml-3 -mb-0.5 mt-1 flex items-center select-none text-[11px] text-[var(--text-muted)] leading-none">
          <span>{message.timestamp}</span>
          {isUser && <DoubleTick status={message.status || 'read'} />}
        </div>
      </motion.div>

      {/* Interactive Quick Reply Starter Chips (Deferred until streaming finishes) */}
      {!message.isStreaming && message.quickReplies && message.quickReplies.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mt-2 ml-1 max-w-[85%] select-none">
          {message.quickReplies.map((reply, index) => (
            <motion.button
              key={index}
              whileTap={{ scale: 0.95 }}
              onClick={() => onQuickReplyClick?.(reply)}
              className="text-[12px] font-medium px-2.5 py-1 rounded-full border shadow-xs transition-colors hover:border-[#00a884] hover:text-[#00a884]"
              style={{
                backgroundColor: 'var(--bg-panel-header)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-primary)'
              }}
            >
              {reply}
            </motion.button>
          ))}
        </div>
      )}
    </div>
  );
};

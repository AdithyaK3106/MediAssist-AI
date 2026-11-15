'use client';

import React from 'react';
import { X, ShieldAlert, FileText, CheckCircle2, Award, Clock, ArrowRight } from 'lucide-react';
import { SpecialistChannel, ChannelId } from '@/types/chat';
import { SpecialistAvatar } from '@/components/common/SpecialistAvatar';
import { motion, AnimatePresence } from 'framer-motion';

interface SpecialistDrawerProps {
  channel: SpecialistChannel;
  isOpen: boolean;
  onClose: () => void;
  onSwitchSpecialist: (id: ChannelId) => void;
}

export const SpecialistDrawer: React.FC<SpecialistDrawerProps> = ({
  channel,
  isOpen,
  onClose,
  onSwitchSpecialist
}) => {
  return (
    <AnimatePresence>
      {isOpen && (
        <motion.aside
          initial={{ x: '100%', opacity: 0.5 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: '100%', opacity: 0.5 }}
          transition={{ type: 'spring', stiffness: 350, damping: 30 }}
          className="w-[380px] min-w-[380px] h-full border-l flex flex-col z-30 select-none overflow-y-auto theme-surface shadow-2xl"
          style={{
            backgroundColor: 'var(--bg-sidebar)',
            borderColor: 'var(--border-subtle)'
          }}
        >
          {/* Top Header */}
          <div
            className="h-[59px] min-h-[59px] px-4 flex items-center justify-between border-b"
            style={{
              backgroundColor: 'var(--bg-panel-header)',
              borderColor: 'var(--border-subtle)'
            }}
          >
            <h3 className="text-[16px] font-semibold text-[var(--text-primary)]">
              Contact Info
            </h3>
            <button
              onClick={onClose}
              className="w-9 h-9 rounded-full flex items-center justify-center text-[var(--icon-default)] hover:bg-[rgba(134,150,160,0.12)] transition-colors"
            >
              <X size={20} />
            </button>
          </div>

          {/* Profile Card Center */}
          <div
            className="p-6 flex flex-col items-center text-center border-b"
            style={{
              backgroundColor: 'var(--bg-sidebar)',
              borderColor: 'var(--border-subtle)'
            }}
          >
            <SpecialistAvatar
              specialist={channel}
              size={96}
              showOnlineDot={true}
              borderMatchColor="var(--bg-sidebar)"
            />

            <h2 className="text-[18px] font-semibold mt-3 text-[var(--text-primary)]">
              {channel.name}
            </h2>

            <span
              className="text-[12px] font-semibold px-2.5 py-0.5 rounded-full mt-1"
              style={{
                backgroundColor: `${channel.avatarColor}1A`,
                color: channel.avatarColor
              }}
            >
              {channel.roleBadge} &bull; {channel.category.toUpperCase()}
            </span>

            <p className="text-[13px] text-[var(--text-secondary)] mt-2 leading-relaxed">
              {channel.statusSubtitle}
            </p>
          </div>

          {/* About / Clinical Bio */}
          <div
            className="p-4 border-b space-y-2"
            style={{
              backgroundColor: 'var(--bg-sidebar)',
              borderColor: 'var(--border-subtle)'
            }}
          >
            <span className="text-[12px] font-bold text-[var(--text-muted)] uppercase tracking-wider">
              Clinical Specialization
            </span>
            <p className="text-[13.5px] text-[var(--text-primary)] leading-normal">
              {channel.infoBio}
            </p>

            <div className="flex items-center gap-2 pt-2 text-[12.5px] text-[var(--text-secondary)]">
              <Award size={16} className="text-[#00a884] shrink-0" />
              <span>{channel.credentials}</span>
            </div>
          </div>

          {/* Clinical Safety Protocol */}
          <div
            className="p-4 border-b space-y-2"
            style={{
              backgroundColor: 'var(--bg-sidebar)',
              borderColor: 'var(--border-subtle)'
            }}
          >
            <span className="text-[12px] font-bold text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1.5">
              <ShieldAlert size={14} className="text-amber-500" />
              Emergency Safety Guardrails
            </span>
            <p className="text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
              MediAssist operates as an AI triage assistant with a deterministic Emergency Veto engine. For acute emergencies (stroke, myocardial infarction, severe hemorrhage), inference is immediately superseded with emergency routing.
            </p>
          </div>

          {/* System Instructions Inspector */}
          <div className="p-4 space-y-2">
            <span className="text-[12px] font-bold text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1.5">
              <FileText size={14} className="text-[#3b82f6]" />
              Persona System Directives
            </span>
            <div
              className="p-3 rounded-lg text-[12px] font-mono leading-relaxed select-text"
              style={{
                backgroundColor: 'var(--bg-panel-header)',
                color: 'var(--text-secondary)'
              }}
            >
              {channel.systemPrompt}
            </div>
          </div>
        </motion.aside>
      )}
    </AnimatePresence>
  );
};
